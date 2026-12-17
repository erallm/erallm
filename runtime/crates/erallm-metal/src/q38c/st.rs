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

impl Store {
    /// Checked checkpoint store opener returning `Err(String)` on missing or corrupt shards
    /// instead of panicking.
    pub fn try_open(dir: &Path) -> Result<Store, String> {
        let manifest = erallm_runtime::checkpoint::open_manifest(dir)
            .map_err(|e| format!("checkpoint {}: {e}", dir.display()))?;
        let ckpt = CheckpointConfig::from_manifest(dir, Arc::clone(&manifest))
            .ok()
            .map(Arc::new);
        Store::open_declared(dir, &manifest, ckpt)
    }

    /// Open the shards of an already validated **Checkpoint** without reopening it by path.
    pub fn try_open_checkpoint(ckpt: Arc<CheckpointConfig>) -> Result<Store, String> {
        let manifest = Arc::clone(ckpt.shared_manifest());
        let dir = ckpt.dir().to_path_buf();
        Store::open_declared(&dir, &manifest, Some(ckpt))
    }

    fn open_declared(
        dir: &Path,
        manifest: &erallm_format::Manifest,
        ckpt: Option<Arc<CheckpointConfig>>,
    ) -> Result<Store, String> {
        let files = erallm_runtime::checkpoint::shard_files(dir, manifest);
        if files.is_empty() {
            return Err(format!(
                "no safetensors shards declared by {}/manifest.json",
                dir.display()
            ));
        }
        let store = Store::open_files(dir, files, &|_, _| true, ckpt)?;
        store
            .reconcile_with_manifest(manifest)
            .map_err(|e| format!("checkpoint {}: {e}", dir.display()))?;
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

    /// Checked filtered store opener returning `Err(String)` on malformed shard headers or conflicts.
    pub fn try_open_filtered(
        dir: &Path,
        files: Vec<PathBuf>,
        keep: &dyn Fn(&Path, &str) -> bool,
    ) -> Result<Store, String> {
        let ckpt = CheckpointConfig::open(dir).ok().map(Arc::new);
        Store::open_files(dir, files, keep, ckpt)
    }

    fn open_files(
        dir: &Path,
        files: Vec<PathBuf>,
        keep: &dyn Fn(&Path, &str) -> bool,
        ckpt: Option<Arc<CheckpointConfig>>,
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
                    let dim = x
                        .as_u64()
                        .ok_or_else(|| format!("{}: tensor {k} invalid shape dim", f.display()))?;
                    shape.push(dim as usize);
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
        let t = try_resolve(dir, &files, all)?;
        let (default_gs, gs_overrides) = quant_gs(ckpt.as_deref());
        Ok(Store {
            dir: dir.into(),
            files,
            maps,
            t,
            default_gs,
            gs_overrides,
            ckpt,
        })
    }

    pub fn open(dir: &Path) -> Store {
        Store::try_open(dir).unwrap_or_else(|e| panic!("{e}"))
    }
    /// R74: a store over an explicit file list (Q38_MOE_MIX overlay / moe3chk): only the tensors `keep(file, name)` accepts
    pub fn open_filtered(
        dir: &Path,
        files: Vec<PathBuf>,
        keep: &dyn Fn(&Path, &str) -> bool,
    ) -> Store {
        Store::try_open_filtered(dir, files, keep).unwrap_or_else(|e| panic!("{e}"))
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
/// 1 = 8-bit) must agree with the single declared embedding when set.
fn try_resolve(
    dir: &Path,
    files: &[PathBuf],
    all: HashMap<String, Vec<TInfo>>,
) -> Result<HashMap<String, TInfo>, String> {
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
    if let (Some(w), Some(s)) = (
        t.get(&format!("{EMB}weight")),
        t.get(&format!("{EMB}scales")),
    ) {
        let b = checked_embed_bits(&w.shape, &s.shape).map_err(|e| format!("{}: {e}", fname(w)))?;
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
        EMB_BITS.store(b, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::{checked_embed_bits, checked_tensor_range, try_resolve, TInfo, EMB};
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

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
        let err = try_resolve(Path::new("."), &[PathBuf::from("shard.safetensors")], all)
            .expect_err("wrapping scales shape must return Err, not panic");
        assert!(err.contains("embed_tokens"), "{err}");
    }
}
