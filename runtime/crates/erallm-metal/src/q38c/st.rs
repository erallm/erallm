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

/// Validate that a manifest-backed store carrying quantized `embed_tokens` explicitly declares
/// `EMB_BASE` as a 2D affine 4|8-bit group-64 tensor matching `bits`.
fn validate_manifest_embed_decl(
    dir: &Path,
    manifest: &erallm_format::Manifest,
    bits: usize,
) -> Result<(), String> {
    match manifest.tensors.get(EMB_BASE) {
        Some(spec)
            if spec.codec == erallm_format::CODEC_AFFINE
                && spec.group_size == Some(64)
                && spec.bits.map(usize::from) == Some(bits)
                && spec.shape.len() == 2 =>
        {
            Ok(())
        }
        Some(spec) => Err(format!(
            "checkpoint {}: unsupported embed_tokens manifest declaration (codec={}, bits={:?}, group_size={:?}, shape={:?}; Metal requires 2D affine 4|8-bit group_size=64)",
            dir.display(),
            spec.codec,
            spec.bits,
            spec.group_size,
            spec.shape
        )),
        None => Err(format!(
            "checkpoint {}: missing affine manifest declaration for {EMB_BASE} (Metal requires affine 4|8-bit group_size=64)",
            dir.display()
        )),
    }
}

fn check_env_emb_q8(dir: &Path, bits: usize) -> Result<(), String> {
    let want = match std::env::var("Q38_EMB_Q8").as_deref() {
        Ok("0") => Some(4),
        Ok("1") => Some(8),
        Ok(v) => return Err(format!("Q38_EMB_Q8={v}: expected 0 | 1")),
        Err(_) => None,
    };
    if let Some(want) = want.filter(|&w| w != bits) {
        return Err(format!(
            "Q38_EMB_Q8 requests {want}-bit embed_tokens but {} holds {bits}-bit",
            dir.display()
        ));
    }
    Ok(())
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

/// Open an optional native manifest for filtered store openers: only genuine absence of
/// `manifest.json` falls back to `(None, None)`; a present but malformed, symlinked, or invalid
/// manifest fails closed instead of silently degrading to unvalidated raw-shard mode.
fn open_optional_manifest(
    dir: &Path,
) -> Result<
    (
        Option<Arc<CheckpointConfig>>,
        Option<Arc<erallm_format::Manifest>>,
    ),
    String,
> {
    let manifest_path = dir.join(erallm_runtime::checkpoint::MANIFEST_FILE);
    match std::fs::symlink_metadata(&manifest_path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok((None, None)),
        Err(e) => Err(format!(
            "checkpoint {}: cannot inspect `{}`: {e}",
            dir.display(),
            erallm_runtime::checkpoint::MANIFEST_FILE
        )),
        Ok(_) => {
            let manifest = erallm_runtime::checkpoint::open_manifest(dir)
                .map_err(|e| format!("checkpoint {}: {e}", dir.display()))?;
            let ckpt = CheckpointConfig::from_manifest(dir, Arc::clone(&manifest))
                .ok()
                .map(Arc::new);
            Ok((ckpt, Some(manifest)))
        }
    }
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
        // Declared checkpoint shards enforce exact Safetensors payload lengths matching
        // `erallm_assets::safetensors::SafetensorsStore`.
        let store = Store::open_files(
            dir,
            files,
            &|_, _| true,
            ckpt,
            Some(Arc::clone(&manifest)),
            true,
        )?;
        store
            .reconcile_with_manifest(&manifest)
            .map_err(|e| format!("checkpoint {}: {e}", dir.display()))?;
        if publish_emb_bits {
            if let Some(b) = store.emb_bits {
                validate_manifest_embed_decl(dir, &manifest, b)?;
                check_env_emb_q8(dir, b)?;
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
        let (ckpt, manifest) = open_optional_manifest(dir)?;
        let store = Store::open_files(dir, files, keep, ckpt, manifest.clone(), false)?;
        if let Some(b) = store.emb_bits {
            if let Some(m) = &manifest {
                validate_manifest_embed_decl(dir, m, b)?;
            }
            check_env_emb_q8(dir, b)?;
            set_emb_bits(b);
        }
        Ok(store)
    }

    /// Checked filtered store opener for staged preflight and worker research overlays
    /// (`Q38_MOE_MIX`, `Q38_MOE_PE`) that never mutates process-wide [`EMB_BITS`].
    pub fn try_open_filtered_staged(
        dir: &Path,
        files: Vec<PathBuf>,
        keep: &dyn Fn(&Path, &str) -> bool,
    ) -> Result<Store, String> {
        let (ckpt, manifest) = open_optional_manifest(dir)?;
        Store::open_files(dir, files, keep, ckpt, manifest, false)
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
        let (t, emb_bits) = try_resolve(dir, &files, all)?;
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
/// silent pick). Detects the `embed_tokens` bit width without mutating process-wide [`EMB_BITS`].
fn try_resolve(
    dir: &Path,
    files: &[PathBuf],
    all: HashMap<String, Vec<TInfo>>,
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
        emb_bits = Some(b);
    }
    Ok((t, emb_bits))
}

#[cfg(test)]
#[path = "st_tests.rs"]
mod tests;
