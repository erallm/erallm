//! Front end, part 1: zero-copy safetensors reader (mmap per shard, header-only parse).
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use erallm_runtime::CheckpointConfig;

#[derive(Clone, Debug)]
pub struct TInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub file: usize,
    pub start: usize,
    pub end: usize,
}

pub struct Store {
    pub dir: PathBuf,
    pub files: Vec<PathBuf>,
    pub maps: Vec<Mmap>,
    pub t: HashMap<String, TInfo>,
    pub default_gs: usize,
    pub gs_overrides: HashMap<String, usize>,
    /// The validated **Checkpoint** configuration this store was opened from (passed explicitly;
    /// `None` for research overlay directories that are not runtime checkpoints).
    pub ckpt: Option<Arc<CheckpointConfig>>,
    /// The validated **Manifest** this store was opened from (`Some` for all declared checkpoint
    /// and manifest-backed overlay stores; `None` for non-manifest filtered overlays).
    pub manifest: Option<Arc<erallm_format::Manifest>>,
    /// Validated `embed_tokens` quantization bit width (`4` or `8`), if `embed_tokens.{weight,scales}`
    /// are present in this store.
    pub emb_bits: Option<usize>,
}

/// Controls whether [`Store::open_files`] checks `Q38_EMB_Q8` and/or publishes [`EMB_BITS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EmbBitsPolicy {
    /// Staged open (preflight / checkpoint / worker overlay): detect `store.emb_bits` only;
    /// defer `Q38_EMB_Q8` and [`EMB_BITS`] publication to effective-triplet preflight + lock.
    Staged,
    /// Standalone declared open ([`Store::try_open`]): check `Q38_EMB_Q8`, then publish
    /// [`EMB_BITS`] only after manifest reconciliation and group-64 checks succeed.
    CheckEnvOnly,
    /// Standalone filtered open ([`Store::try_open_filtered`]): check `Q38_EMB_Q8` and publish.
    CheckEnvAndPublish,
}

/// Default affine `group_size` and per-tensor overrides declared by the validated **Manifest**
/// (defaults to `64` with no overrides for non-checkpoint research overlay directories).
fn quant_gs(ckpt: Option<&CheckpointConfig>) -> (usize, HashMap<String, usize>) {
    match ckpt {
        Some(ckpt) => (
            ckpt.default_quant().group_size,
            ckpt.quant_overrides()
                .iter()
                .map(|(k, h)| (k.clone(), h.group_size))
                .collect(),
        ),
        None => (64, HashMap::new()),
    }
}

/// Infer `(gs, bits)` for an MLX affine-quantized matrix from `weight.shape[-1]` (`wc` u32 words),
/// `scales.shape[-1]` (`ng` groups), and optional manifest `group_size` hint (`64` or `128`).
pub use erallm_assets::safetensors::infer_affine_gs_bits;

pub(crate) fn checked_tensor_range(
    file_len: usize,
    header_len: u64,
    o0: u64,
    o1: u64,
) -> Result<(usize, usize), String> {
    erallm_assets::safetensors::checked_tensor_range(file_len, header_len, o0, o1).map_err(|e| {
        match e {
            erallm_format::FormatError::Contract(msg) => msg,
            other => other.to_string(),
        }
    })
}

/// Enforce exact Safetensors payload length (`actual_bytes == prod(shape) * dtype_bytes`) using
/// the same scalar dtype widths and checked arithmetic as `erallm_assets::safetensors`.
fn validate_tensor_payload_len(
    dtype: &str,
    shape: &[usize],
    actual_bytes: usize,
) -> Result<(), String> {
    let elem_bytes = erallm_assets::safetensors::safetensors_dtype_elem_bytes(dtype)
        .ok_or_else(|| format!("unsupported dtype '{dtype}'"))?;
    let mut numel: usize = 1;
    for &d in shape {
        numel = numel
            .checked_mul(d)
            .ok_or_else(|| "shape element count overflow".to_string())?;
    }
    let expected_bytes = numel
        .checked_mul(elem_bytes)
        .ok_or_else(|| "byte size overflow".to_string())?;
    if actual_bytes != expected_bytes {
        return Err(format!(
            "byte len {actual_bytes} != expected {expected_bytes} ({dtype} shape={shape:?})"
        ));
    }
    Ok(())
}

impl Store {
    /// Checked checkpoint store opener returning `Err(String)` on missing or corrupt shards
    /// instead of panicking.
    pub fn try_open(dir: &Path) -> Result<Store, String> {
        let manifest = erallm_runtime::checkpoint::open_manifest(dir)
            .map_err(|e| format!("checkpoint {}: {e}", dir.display()))?;
        let ckpt = CheckpointConfig::from_manifest(dir, Arc::clone(&manifest))
            .ok()
            .map(Arc::new);
        Store::open_declared(dir, manifest, ckpt, true)
    }

    /// Checked checkpoint store opener for staged preflight and worker overlay loads: runs the
    /// same manifest and shard validation as [`Self::try_open`], without mutating process-wide
    /// [`EMB_BITS`] or enforcing `Q38_EMB_Q8` against an individual overlay store.
    pub fn try_open_staged(dir: &Path) -> Result<Store, String> {
        let manifest = erallm_runtime::checkpoint::open_manifest(dir)
            .map_err(|e| format!("checkpoint {}: {e}", dir.display()))?;
        let ckpt = CheckpointConfig::from_manifest(dir, Arc::clone(&manifest))
            .ok()
            .map(Arc::new);
        Store::open_declared(dir, manifest, ckpt, false)
    }

    /// Open the shards of an already validated **Checkpoint** without reopening it by path or
    /// mutating process-wide [`EMB_BITS`]; callers publish [`Store::emb_bits`] only after all
    /// preflight checks pass.
    pub fn try_open_checkpoint(ckpt: Arc<CheckpointConfig>) -> Result<Store, String> {
        let manifest = Arc::clone(ckpt.shared_manifest());
        let dir = ckpt.dir().to_path_buf();
        Store::open_declared(&dir, manifest, Some(ckpt), false)
    }

    fn open_declared(
        dir: &Path,
        manifest: Arc<erallm_format::Manifest>,
        ckpt: Option<Arc<CheckpointConfig>>,
        publish_emb_bits: bool,
    ) -> Result<Store, String> {
        let files = erallm_runtime::checkpoint::shard_files(dir, &manifest);
        if files.is_empty() {
            return Err(format!(
                "no safetensors shards declared by {}/manifest.json",
                dir.display()
            ));
        }
        let emb_policy = if publish_emb_bits {
            EmbBitsPolicy::CheckEnvOnly
        } else {
            EmbBitsPolicy::Staged
        };
        // Declared checkpoint shards enforce exact Safetensors payload lengths matching
        // `erallm_assets::safetensors::SafetensorsStore`.
        let store = Store::open_files(
            dir,
            files,
            &|_, _| true,
            ckpt,
            Some(Arc::clone(&manifest)),
            true,
            emb_policy,
        )?;
        store
            .reconcile_with_manifest(&manifest)
            .map_err(|e| format!("checkpoint {}: {e}", dir.display()))?;
        if publish_emb_bits {
            if let Some(b) = store.emb_bits {
                if let Some(spec) = manifest.tensors.get(EMB_BASE) {
                    if spec.codec != erallm_format::CODEC_AFFINE
                        || spec.group_size != Some(64)
                        || spec.bits.map(usize::from) != Some(b)
                    {
                        return Err(format!(
                            "checkpoint {}: unsupported embed_tokens manifest declaration (codec={}, bits={:?}, group_size={:?}; Metal requires affine 4|8-bit group_size=64)",
                            dir.display(),
                            spec.codec,
                            spec.bits,
                            spec.group_size
                        ));
                    }
                }
                set_emb_bits(b);
            }
        }
        Ok(store)
    }

    /// Normalized checkpoint-relative key of shard `fi` (never collapsed to a basename).
    pub fn shard_name(&self, fi: usize) -> String {
        erallm_assets::reconcile::shard_key(&self.dir, &self.files[fi])
            .unwrap_or_else(|_| self.files[fi].to_string_lossy().into_owned())
    }

    /// Two-way reconciliation of every tensor header with the **Manifest** declarations.
    pub fn reconcile_with_manifest(
        &self,
        manifest: &erallm_format::Manifest,
    ) -> erallm_format::Result<()> {
        use erallm_assets::reconcile::{reconcile_headers, shard_key, HeaderEntry};
        let mut headers = HashMap::with_capacity(self.t.len());
        for (k, ti) in &self.t {
            headers.insert(
                k.clone(),
                HeaderEntry {
                    shard: shard_key(&self.dir, &self.files[ti.file])?,
                    dtype: ti.dtype.clone(),
                    shape: ti.shape.clone(),
                },
            );
        }
        reconcile_headers(manifest, &headers)
    }

    /// Checked filtered store opener for non-manifest research overlays (`Q38_MOE_MIX`, `Q38_MOE_PE`).
    ///
    /// Returns `Err(String)` on malformed shard headers, OOB/inverted byte ranges, or duplicate keys.
    /// Explicitly passes `validate_payload_len = false` so research overlay files are not restricted
    /// to standard declared-checkpoint payload-length / dtype rules; declared checkpoint openers
    /// ([`Self::try_open`], [`Self::try_open_checkpoint`]) always pass `validate_payload_len = true`.
    pub fn try_open_filtered(
        dir: &Path,
        files: Vec<PathBuf>,
        keep: &dyn Fn(&Path, &str) -> bool,
    ) -> Result<Store, String> {
        let ckpt = CheckpointConfig::open(dir).ok().map(Arc::new);
        let manifest = ckpt.as_ref().map(|c| Arc::clone(c.shared_manifest()));
        Store::open_files(
            dir,
            files,
            keep,
            ckpt,
            manifest,
            false,
            EmbBitsPolicy::CheckEnvAndPublish,
        )
    }

    /// Checked filtered store opener for staged preflight and worker research overlays
    /// (`Q38_MOE_MIX`, `Q38_MOE_PE`) that never mutates process-wide [`EMB_BITS`].
    pub fn try_open_filtered_staged(
        dir: &Path,
        files: Vec<PathBuf>,
        keep: &dyn Fn(&Path, &str) -> bool,
    ) -> Result<Store, String> {
        let ckpt = CheckpointConfig::open(dir).ok().map(Arc::new);
        let manifest = ckpt.as_ref().map(|c| Arc::clone(c.shared_manifest()));
        Store::open_files(
            dir,
            files,
            keep,
            ckpt,
            manifest,
            false,
            EmbBitsPolicy::Staged,
        )
    }

    /// Open and index an explicit list of Safetensors shards.
    ///
    /// When `validate_payload_len` is `true` (all declared checkpoint stores), every retained tensor
    /// must have a known scalar dtype and an exact payload span `end - start == prod(shape) * dtype_bytes`.
    /// When `false` (filtered research overlays via [`Self::try_open_filtered`]), header structure,
    /// checked shape conversion, and checked offset bounds are still enforced without rejecting custom
    /// research dtypes or non-standard packed spans.
    fn open_files(
        dir: &Path,
        files: Vec<PathBuf>,
        keep: &dyn Fn(&Path, &str) -> bool,
        ckpt: Option<Arc<CheckpointConfig>>,
        manifest: Option<Arc<erallm_format::Manifest>>,
        validate_payload_len: bool,
        emb_policy: EmbBitsPolicy,
    ) -> Result<Store, String> {
        let (mut maps, mut all) = (vec![], HashMap::<String, Vec<TInfo>>::new());
        for (fi, f) in files.iter().enumerate() {
            let file = File::open(f).map_err(|e| format!("open {}: {e}", f.display()))?;
            let m =
                unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap {}: {e}", f.display()))?;
            if m.len() < 8 {
                return Err(format!("{}: file too short ({})", f.display(), m.len()));
            }
            let hlen_bytes: [u8; 8] = m[..8]
                .try_into()
                .map_err(|_| format!("{}: failed to read 8-byte header length", f.display()))?;
            let hlen = u64::from_le_bytes(hlen_bytes);
            let (hdr_end, _) = checked_tensor_range(m.len(), hlen, 0, 0)
                .map_err(|e| format!("{}: {e}", f.display()))?;
            let h: serde_json::Value = serde_json::from_slice(&m[8..hdr_end])
                .map_err(|e| format!("{}: invalid safetensors JSON header: {e}", f.display()))?;
            let obj = h
                .as_object()
                .ok_or_else(|| format!("{}: safetensors header is not an object", f.display()))?;
            for (k, v) in obj {
                if k == "__metadata__" || !keep(f, k) {
                    continue;
                }
                let o = v["data_offsets"]
                    .as_array()
                    .ok_or_else(|| format!("{}: tensor {k} missing data_offsets", f.display()))?;
                if o.len() != 2 {
                    return Err(format!(
                        "{}: tensor {k} data_offsets must have len 2",
                        f.display()
                    ));
                }
                let o0 = o[0]
                    .as_u64()
                    .ok_or_else(|| format!("{}: tensor {k} invalid start offset", f.display()))?;
                let o1 = o[1]
                    .as_u64()
                    .ok_or_else(|| format!("{}: tensor {k} invalid end offset", f.display()))?;
                let (start, end) = checked_tensor_range(m.len(), hlen, o0, o1)
                    .map_err(|e| format!("{}: tensor {k}: {e}", f.display()))?;
                let dtype = v["dtype"]
                    .as_str()
                    .ok_or_else(|| format!("{}: tensor {k} missing dtype", f.display()))?
                    .to_string();
                let shape_arr = v["shape"]
                    .as_array()
                    .ok_or_else(|| format!("{}: tensor {k} missing shape", f.display()))?;
                let mut shape = Vec::with_capacity(shape_arr.len());
                for x in shape_arr {
                    let dim_u64 = x
                        .as_u64()
                        .ok_or_else(|| format!("{}: tensor {k} invalid shape dim", f.display()))?;
                    let dim = usize::try_from(dim_u64).map_err(|_| {
                        format!(
                            "{}: tensor {k} shape dimension {dim_u64} overflows usize",
                            f.display()
                        )
                    })?;
                    shape.push(dim);
                }
                if validate_payload_len {
                    validate_tensor_payload_len(&dtype, &shape, end - start)
                        .map_err(|e| format!("{}: tensor {k}: {e}", f.display()))?;
                }
                all.entry(k.clone()).or_default().push(TInfo {
                    dtype,
                    shape,
                    file: fi,
                    start,
                    end,
                });
            }
            maps.push(m);
        }
        let (t, emb_bits) = try_resolve(dir, &files, all, emb_policy)?;
        let (default_gs, gs_overrides) = quant_gs(ckpt.as_deref());
        Ok(Store {
            dir: dir.into(),
            files,
            maps,
            t,
            default_gs,
            gs_overrides,
            ckpt,
            manifest,
            emb_bits,
        })
    }

    pub fn open(dir: &Path) -> Store {
        Store::try_open(dir).unwrap_or_else(|e| panic!("{e}"))
    }
    /// Nonpublishing opener for worker overlay loaders (`Loader::new`).
    pub fn open_staged(dir: &Path) -> Store {
        Store::try_open_staged(dir).unwrap_or_else(|e| panic!("{e}"))
    }
    /// R74: a store over an explicit file list (Q38_MOE_MIX overlay / moe3chk): only the tensors `keep(file, name)` accepts
    pub fn open_filtered(
        dir: &Path,
        files: Vec<PathBuf>,
        keep: &dyn Fn(&Path, &str) -> bool,
    ) -> Store {
        Store::try_open_filtered(dir, files, keep).unwrap_or_else(|e| panic!("{e}"))
    }
    /// Nonpublishing filtered opener for worker research overlays (`moe_frt::mix_store`, `moe_pe`).
    pub fn open_filtered_staged(
        dir: &Path,
        files: Vec<PathBuf>,
        keep: &dyn Fn(&Path, &str) -> bool,
    ) -> Store {
        Store::try_open_filtered_staged(dir, files, keep).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn affine_gs_hint(&self, base: &str) -> Option<usize> {
        Some(
            self.gs_overrides
                .get(base)
                .copied()
                .unwrap_or(self.default_gs),
        )
    }
    pub fn bytes(&self, name: &str) -> &[u8] {
        let i = self
            .t
            .get(name)
            .unwrap_or_else(|| panic!("tensor {name} not found"));
        &self.maps[i.file][i.start..i.end]
    }
    pub fn info(&self, name: &str) -> &TInfo {
        &self.t[name]
    }
}

/// R72: MLX embed_tokens bit width of the opened checkpoint (4 | 8; 0 = no embedding seen: 4), set by Store::open and
/// read by the k_embed / k_mtp_in codegen (main.rs opens Q38_MODEL before any kernel library is built)
pub static EMB_BITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub fn emb_bits() -> usize {
    match EMB_BITS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => 4,
        b => b,
    }
}
pub fn set_emb_bits(b: usize) {
    EMB_BITS.store(b, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) struct EmbBitsTestGuard {
    prev: usize,
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl EmbBitsTestGuard {
    pub(crate) fn set(val: usize) -> Self {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = EMB_BITS.swap(val, std::sync::atomic::Ordering::Relaxed);
        Self { prev, _lock: lock }
    }
}

#[cfg(test)]
impl Drop for EmbBitsTestGuard {
    fn drop(&mut self) {
        EMB_BITS.store(self.prev, std::sync::atomic::Ordering::Relaxed);
    }
}
const EMB_BASE: &str = "language_model.model.embed_tokens";
const EMB: &str = "language_model.model.embed_tokens.";
fn checked_embed_bits(w_shape: &[usize], s_shape: &[usize]) -> Result<usize, String> {
    if w_shape.len() < 2 || s_shape.len() < 2 || s_shape[1] == 0 {
        return Err("malformed embed_tokens shape".to_string());
    }
    match infer_affine_gs_bits(w_shape[1], s_shape[1], Some(64)) {
        Some((64, b @ (4 | 8))) => Ok(b),
        _ => Err(format!(
            "unsupported embed_tokens shape weight={w_shape:?} scales={s_shape:?} (only 4 | 8-bit g64 supported)"
        )),
    }
}

/// Fail-closed resolver: a tensor name present in more than one shard is a hard error (never a
/// silent pick). Records the `embed_tokens` bit width for kernel codegen; `Q38_EMB_Q8` (0 = 4-bit,
/// 1 = 8-bit) must agree with the single declared embedding when set on standalone opens.
fn try_resolve(
    dir: &Path,
    files: &[PathBuf],
    all: HashMap<String, Vec<TInfo>>,
    emb_policy: EmbBitsPolicy,
) -> Result<(HashMap<String, TInfo>, Option<usize>), String> {
    let fname = |i: &TInfo| {
        files[i.file]
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| files[i.file].display().to_string())
    };
    let mut t = HashMap::with_capacity(all.len());
    for (k, mut v) in all {
        if v.len() != 1 {
            return Err(format!(
                "store {}: tensor {k} in several files: {:?}",
                dir.display(),
                v.iter().map(&fname).collect::<Vec<_>>()
            ));
        }
        t.insert(k, v.pop().expect("one entry"));
    }
    let mut emb_bits = None;
    if let (Some(w), Some(s)) = (
        t.get(&format!("{EMB}weight")),
        t.get(&format!("{EMB}scales")),
    ) {
        let b = checked_embed_bits(&w.shape, &s.shape).map_err(|e| format!("{}: {e}", fname(w)))?;
        if emb_policy != EmbBitsPolicy::Staged {
            let want = match std::env::var("Q38_EMB_Q8").as_deref() {
                Ok("0") => Some(4),
                Ok("1") => Some(8),
                Ok(v) => return Err(format!("Q38_EMB_Q8={v}: expected 0 | 1")),
                Err(_) => None,
            };
            if let Some(want) = want.filter(|&w| w != b) {
                return Err(format!(
                    "Q38_EMB_Q8 requests {want}-bit embed_tokens but {} holds {b}-bit",
                    dir.display()
                ));
            }
            if emb_policy == EmbBitsPolicy::CheckEnvAndPublish {
                set_emb_bits(b);
            }
        }
        emb_bits = Some(b);
    }
    Ok((t, emb_bits))
}

#[cfg(test)]
mod tests {
    use super::{
        checked_embed_bits, checked_tensor_range, try_resolve, validate_tensor_payload_len,
        EmbBitsPolicy, Store, TInfo, EMB,
    };
    use erallm_runtime::CheckpointConfig;
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    fn write_raw_safetensors(path: &Path, header_json: &str, payload_len: usize) {
        let hb = header_json.as_bytes();
        let mut raw = (hb.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(hb);
        raw.resize(raw.len() + payload_len, 0u8);
        std::fs::write(path, raw).expect("write raw safetensors");
    }

    fn declared_raw_bf16_checkpoint(name: &str, shape: &[usize]) -> (PathBuf, PathBuf) {
        use erallm_runtime::fixtures::{
            qwen4_checkpoint, read_manifest, write_manifest, EMBED_SHARD,
        };
        let dir = qwen4_checkpoint(name);
        let _ = std::fs::remove_file(dir.join("weights_00001.bin"));
        let mut manifest = read_manifest(&dir);
        manifest["tensors"] = serde_json::json!({
            "layers.0.norm": {
                "codec": "raw",
                "dtype": "BF16",
                "shape": shape,
                "shard": EMBED_SHARD
            }
        });
        write_manifest(&dir, &manifest);
        let shard = dir.join(EMBED_SHARD);
        (dir, shard)
    }

    #[test]
    fn validate_tensor_payload_len_checks_dtype_overflow_and_exact_span() {
        assert!(validate_tensor_payload_len("BF16", &[2], 4).is_ok());
        assert!(validate_tensor_payload_len("U8", &[], 1).is_ok());
        assert!(validate_tensor_payload_len("F32", &[0, 4], 0).is_ok());

        let short = validate_tensor_payload_len("BF16", &[2], 2).unwrap_err();
        assert!(short.contains("byte len 2 != expected 4"), "{short}");
        let overlong = validate_tensor_payload_len("BF16", &[2], 6).unwrap_err();
        assert!(overlong.contains("byte len 6 != expected 4"), "{overlong}");
        let elem_ovf =
            validate_tensor_payload_len("U8", &[1usize << 40, 1usize << 40], 0).unwrap_err();
        assert!(elem_ovf.contains("element count overflow"), "{elem_ovf}");
        let byte_ovf = validate_tensor_payload_len("BF16", &[(usize::MAX / 2) + 1], 0).unwrap_err();
        assert!(byte_ovf.contains("byte size overflow"), "{byte_ovf}");
        let unk = validate_tensor_payload_len("CUSTOM_Q3", &[2], 4).unwrap_err();
        assert!(unk.contains("unsupported dtype 'CUSTOM_Q3'"), "{unk}");
    }

    #[test]
    fn declared_store_enforces_exact_payload_len_while_filtered_overlay_opts_out() {
        use erallm_runtime::fixtures::cleanup;

        let (dir, shard) = declared_raw_bf16_checkpoint("metal_st_payload_len", &[2]);

        // 1. Valid exact payload span passes both try_open and try_open_checkpoint.
        write_raw_safetensors(
            &shard,
            r#"{"layers.0.norm":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#,
            8,
        );
        let ckpt = Arc::new(CheckpointConfig::open(&dir).expect("open valid manifest"));
        let st_open = Store::try_open(&dir).expect("exact span passes try_open");
        assert_eq!(st_open.bytes("layers.0.norm").len(), 4);
        let st_ckpt = Store::try_open_checkpoint(Arc::clone(&ckpt))
            .expect("exact span passes try_open_checkpoint");
        assert_eq!(st_ckpt.bytes("layers.0.norm").len(), 4);
        drop((st_open, st_ckpt));

        // 2. Short-but-in-bounds span ([0, 2] for BF16 [2], needs 4 B) is rejected by declared openers.
        let short_hdr = r#"{"layers.0.norm":{"dtype":"BF16","shape":[2],"data_offsets":[0,2]}}"#;
        write_raw_safetensors(&shard, short_hdr, 8);
        let err_open = Store::try_open(&dir).err().expect("short span rejected");
        assert!(err_open.contains("byte len 2 != expected 4"), "{err_open}");
        let err_ckpt = Store::try_open_checkpoint(Arc::clone(&ckpt))
            .err()
            .expect("short span rejected by try_open_checkpoint");
        assert!(err_ckpt.contains("byte len 2 != expected 4"), "{err_ckpt}");

        // 3. Overlong-but-in-bounds span ([0, 6] for BF16 [2]) is rejected by declared openers.
        write_raw_safetensors(
            &shard,
            r#"{"layers.0.norm":{"dtype":"BF16","shape":[2],"data_offsets":[0,6]}}"#,
            8,
        );
        let err_over = Store::try_open(&dir).err().expect("overlong span rejected");
        assert!(err_over.contains("byte len 6 != expected 4"), "{err_over}");
        let err_over_ckpt = Store::try_open_checkpoint(Arc::clone(&ckpt))
            .err()
            .expect("overlong span rejected by try_open_checkpoint");
        assert!(
            err_over_ckpt.contains("byte len 6 != expected 4"),
            "{err_over_ckpt}"
        );

        // 4. Shape element-count overflow, byte-size overflow, and unknown dtype fail cleanly (no panic).
        let huge_dim = 1usize << 40;
        write_raw_safetensors(
            &shard,
            &format!(
                r#"{{"layers.0.norm":{{"dtype":"U8","shape":[{huge_dim},{huge_dim}],"data_offsets":[0,0]}}}}"#
            ),
            8,
        );
        let err_ovf = Store::try_open_checkpoint(Arc::clone(&ckpt))
            .err()
            .expect("shape mul overflow rejected");
        assert!(err_ovf.contains("element count overflow"), "{err_ovf}");

        let half_max_plus_1 = (usize::MAX / 2) + 1;
        write_raw_safetensors(
            &shard,
            &format!(
                r#"{{"layers.0.norm":{{"dtype":"BF16","shape":[{half_max_plus_1}],"data_offsets":[0,0]}}}}"#
            ),
            8,
        );
        let err_bovf = Store::try_open_checkpoint(Arc::clone(&ckpt))
            .err()
            .expect("byte size overflow rejected");
        assert!(err_bovf.contains("byte size overflow"), "{err_bovf}");

        let custom_hdr =
            r#"{"layers.0.norm":{"dtype":"CUSTOM_F4","shape":[2],"data_offsets":[0,4]}}"#;
        write_raw_safetensors(&shard, custom_hdr, 8);
        let err_dtype = Store::try_open(&dir).err().expect("unknown dtype rejected");
        assert!(
            err_dtype.contains("unsupported dtype 'CUSTOM_F4'"),
            "{err_dtype}"
        );

        // 5. Filtered research overlay path explicitly opts out (`validate_payload_len = false`),
        //    while still enforcing offset-bounds checks.
        let filtered_custom = Store::try_open_filtered(&dir, vec![shard.clone()], &|_, _| true)
            .expect("filtered overlay allows custom research dtype");
        assert_eq!(filtered_custom.bytes("layers.0.norm").len(), 4);
        drop(filtered_custom);

        write_raw_safetensors(&shard, short_hdr, 8);
        let filtered_short = Store::try_open_filtered(&dir, vec![shard.clone()], &|_, _| true)
            .expect("filtered overlay opts out of strict payload-length equality");
        assert_eq!(filtered_short.bytes("layers.0.norm").len(), 2);
        drop(filtered_short);

        // Bounds / inverted offsets are still rejected on the filtered path.
        write_raw_safetensors(
            &shard,
            r#"{"layers.0.norm":{"dtype":"BF16","shape":[2],"data_offsets":[6,2]}}"#,
            8,
        );
        let err_inv = Store::try_open_filtered(&dir, vec![shard], &|_, _| true)
            .err()
            .expect("filtered overlay still rejects inverted offsets");
        assert!(err_inv.contains("inverted data_offsets"), "{err_inv}");

        cleanup(&dir);
    }

    #[test]
    fn checked_tensor_range_rejects_wrapping_and_oob_offsets() {
        assert_eq!(checked_tensor_range(1024, 16, 0, 100).unwrap(), (24, 124));
        // Short-but-in-bounds spans remain accepted by checked_tensor_range.
        assert_eq!(checked_tensor_range(1024, 16, 0, 2).unwrap(), (24, 26));
        assert_eq!(
            checked_tensor_range(4, 0, 0, 0).unwrap_err(),
            "file len 4 < 8-byte safetensors header"
        );
        assert_eq!(
            checked_tensor_range(1024, u64::MAX, 0, 0).unwrap_err(),
            format!("header end 8 + {} overflows usize", u64::MAX)
        );
        assert_eq!(
            checked_tensor_range(1024, 2000, 0, 0).unwrap_err(),
            "header end 2008 exceeds file len 1024"
        );
        assert_eq!(
            checked_tensor_range(1024, 16, u64::MAX - 8, u64::MAX).unwrap_err(),
            format!("start offset 24 + {} overflows usize", u64::MAX - 8)
        );
        assert_eq!(
            checked_tensor_range(1024, 16, 0, u64::MAX - 8).unwrap_err(),
            format!("end offset 24 + {} overflows usize", u64::MAX - 8)
        );
        assert_eq!(
            checked_tensor_range(1024, 16, 64, 32).unwrap_err(),
            "inverted data_offsets [64, 32]"
        );
        assert_eq!(
            checked_tensor_range(1024, 16, 0, 1001).unwrap_err(),
            "byte range [24..1025] exceeds file len 1024"
        );
    }

    #[test]
    fn checked_embed_bits_rejects_overflow_div_zero_and_non_exact_ratios() {
        assert_eq!(checked_embed_bits(&[16, 32], &[16, 4]).unwrap(), 4);
        assert_eq!(checked_embed_bits(&[16, 64], &[16, 4]).unwrap(), 8);
        // Overflow in s.shape[1] * 64 (would wrap to 0 and panic on div-by-zero in release).
        assert!(checked_embed_bits(&[1, 8], &[1, 1usize << 58]).is_err());
        // Overflow in w.shape[1] * 32.
        assert!(checked_embed_bits(&[1, usize::MAX], &[1, 1]).is_err());
        // Non-exact ratio (9 * 32 / 64 = 4.5, must not truncate to 4).
        assert!(checked_embed_bits(&[1, 9], &[1, 1]).is_err());
        // Valid for gs=128 (32*32 / 128 = 8) but not gs=64.
        assert!(checked_embed_bits(&[1, 32], &[1, 1]).is_err());
        assert!(checked_embed_bits(&[1], &[1, 1]).is_err());
        assert!(checked_embed_bits(&[1, 8], &[1, 0]).is_err());

        // End-to-end try_resolve fails cleanly without panicking on wrapping scales shape.
        let mut all = HashMap::new();
        all.insert(
            format!("{EMB}weight"),
            vec![TInfo {
                dtype: "U32".into(),
                shape: vec![1, 8],
                file: 0,
                start: 0,
                end: 32,
            }],
        );
        all.insert(
            format!("{EMB}scales"),
            vec![TInfo {
                dtype: "BF16".into(),
                shape: vec![1, 1usize << 58],
                file: 0,
                start: 32,
                end: 34,
            }],
        );
        let err = try_resolve(
            Path::new("."),
            &[PathBuf::from("shard.safetensors")],
            all,
            EmbBitsPolicy::Staged,
        )
        .expect_err("wrapping scales shape must return Err, not panic");
        assert!(err.contains("embed_tokens"), "{err}");
    }

    #[test]
    fn try_open_checkpoint_detects_emb_bits_without_mutating_global() {
        use super::{emb_bits, EmbBitsTestGuard, EMB_BITS};
        use erallm_runtime::fixtures::{cleanup, qwen4_embed_checkpoint};
        use std::sync::atomic::Ordering;

        let _guard = EmbBitsTestGuard::set(8);
        let dir = qwen4_embed_checkpoint("metal_st_emb_bits_no_mutate", 4, 248_320);
        let ckpt = Arc::new(CheckpointConfig::open(&dir).expect("open valid embed checkpoint"));

        let store = Store::try_open_checkpoint(Arc::clone(&ckpt))
            .expect("try_open_checkpoint opens 4-bit embed_tokens");
        assert_eq!(store.emb_bits, Some(4));
        assert_eq!(EMB_BITS.load(Ordering::Relaxed), 8);
        assert_eq!(emb_bits(), 8);
        drop(store);

        // Standalone CLI path (`try_open`) keeps publishing `EMB_BITS`.
        let legacy = Store::try_open(&dir).expect("try_open opens 4-bit embed_tokens");
        assert_eq!(legacy.emb_bits, Some(4));
        assert_eq!(EMB_BITS.load(Ordering::Relaxed), 4);
        assert_eq!(emb_bits(), 4);
        drop(legacy);

        cleanup(&dir);
    }
}
