//! Zero-copy multi-shard Safetensors loader driven by the native **Manifest** shard list.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use std::collections::BTreeSet;

use erallm_format::{FormatError, Manifest, Result};
use serde_json::Value;

use crate::mmap::MmapFile;

/// Metadata for a single tensor slice within a Safetensors shard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDescriptor {
    /// Raw Safetensors dtype string (e.g. `"U16"`, `"F16"`, `"BF16"`, `"U32"`).
    pub dtype_name: String,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Shard index inside [`SafetensorsStore::files`].
    pub file_index: usize,
    /// Absolute byte start offset within the shard file.
    pub start: usize,
    /// Absolute byte end offset within the shard file.
    pub end: usize,
}

impl TensorDescriptor {
    /// Exact payload length in bytes.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }
}

/// Element byte width for every standard HuggingFace Safetensors scalar dtype.
pub fn safetensors_dtype_elem_bytes(dtype_name: &str) -> Option<usize> {
    match dtype_name {
        "F64" | "I64" | "U64" => Some(8),
        "F32" | "I32" | "U32" => Some(4),
        "F16" | "BF16" | "I16" | "U16" => Some(2),
        "F8_E4M3" | "F8_E5M2" | "I8" | "U8" | "BOOL" => Some(1),
        _ => None,
    }
}

/// Checked `[start, end)` byte offset calculation for a Safetensors tensor entry.
pub fn checked_tensor_range(
    file_len: usize,
    header_len: u64,
    o0: u64,
    o1: u64,
) -> Result<(usize, usize)> {
    if file_len < 8 {
        return Err(FormatError::Contract(format!(
            "file len {file_len} < 8-byte safetensors header"
        )));
    }
    let n = usize::try_from(header_len)
        .map_err(|_| FormatError::Contract(format!("header len {header_len} overflows usize")))?;
    let data_base = 8usize
        .checked_add(n)
        .ok_or_else(|| FormatError::Contract(format!("header end 8 + {n} overflows usize")))?;
    if data_base > file_len {
        return Err(FormatError::Contract(format!(
            "header end {data_base} exceeds file len {file_len}"
        )));
    }
    if o1 < o0 {
        return Err(FormatError::Contract(format!(
            "inverted data_offsets [{o0}, {o1}]"
        )));
    }
    let off0 = usize::try_from(o0)
        .map_err(|_| FormatError::Contract(format!("o0 {o0} overflows usize")))?;
    let off1 = usize::try_from(o1)
        .map_err(|_| FormatError::Contract(format!("o1 {o1} overflows usize")))?;
    let start = data_base.checked_add(off0).ok_or_else(|| {
        FormatError::Contract(format!("start offset {data_base} + {off0} overflows usize"))
    })?;
    let end = data_base.checked_add(off1).ok_or_else(|| {
        FormatError::Contract(format!("end offset {data_base} + {off1} overflows usize"))
    })?;
    if end > file_len {
        return Err(FormatError::Contract(format!(
            "byte range [{start}..{end}] exceeds file len {file_len}"
        )));
    }
    Ok((start, end))
}

/// Infer `(group_size, bits)` for an MLX affine-quantized matrix from `weight.shape[-1]` (`wc` u32 words),
/// `scales.shape[-1]` (`ng` groups), and an optional manifest-derived group size hint.
pub fn infer_affine_gs_bits(wc: usize, ng: usize, cfg_gs: Option<usize>) -> Option<(usize, usize)> {
    if ng == 0 {
        return None;
    }
    let try_gs = |gs: usize| -> Option<(usize, usize)> {
        let k = ng.checked_mul(gs)?;
        let total_bits = wc.checked_mul(32)?;
        if k == 0 || total_bits % k != 0 {
            return None;
        }
        let bits = total_bits / k;
        (bits == 4 || bits == 8).then_some((gs, bits))
    };
    if let Some(gs) = cfg_gs {
        if let Some(res) = try_gs(gs) {
            return Some(res);
        }
    }
    for gs in [64usize, 128, 32] {
        if Some(gs) == cfg_gs {
            continue;
        }
        if let Some(res) = try_gs(gs) {
            return Some(res);
        }
    }
    None
}

/// Sorted, de-duplicated Safetensors shard file names referenced by a **Manifest**.
pub fn manifest_shard_names(manifest: &Manifest) -> Vec<String> {
    let mut names = BTreeSet::new();
    for t in manifest.tensors.values() {
        if let Some(shard) = &t.shard {
            names.insert(shard.clone());
        }
        for g in t.groups.iter().flatten() {
            names.insert(g.shard.clone());
        }
    }
    names.into_iter().collect()
}

/// Verify that sorted `(start, end)` tensor byte spans form an exact contiguous,
/// non-overlapping partition of `[0, data_len]` (including boundary-placed 0-byte tensors).
fn validate_contiguous_spans(
    path: &Path,
    spans: &mut [(u64, u64, &str)],
    data_len: u64,
) -> Result<()> {
    spans.sort_unstable_by_key(|&(o0, o1, _)| (o0, o1));
    let mut cursor = 0u64;
    let mut prev_name: Option<&str> = None;
    for &(o0, o1, name) in spans.iter() {
        if o0 < cursor {
            return Err(FormatError::Contract(format!(
                "{}: overlapping tensor spans: `{}` overlaps `{name}` at offset {o0} (prev end {cursor})",
                path.display(),
                prev_name.unwrap_or("<start>")
            )));
        }
        if o0 > cursor {
            return Err(FormatError::Contract(format!(
                "{}: unmapped gap [{cursor}, {o0}) before `{name}`",
                path.display()
            )));
        }
        cursor = o1;
        prev_name = Some(name);
    }
    if cursor != data_len {
        return Err(FormatError::Contract(format!(
            "{}: trailing unindexed bytes: data end {cursor} != data length {data_len}",
            path.display()
        )));
    }
    Ok(())
}

/// Memory-mapped multi-shard Safetensors directory loader.
#[derive(Debug)]
pub struct SafetensorsStore {
    dir: PathBuf,
    files: Vec<PathBuf>,
    maps: Vec<MmapFile>,
    tensors: HashMap<String, TensorDescriptor>,
}

impl SafetensorsStore {
    /// Map exactly the shards referenced by a validated native **Manifest** and reconcile every
    /// header with the declarations two-way ([`crate::reconcile::reconcile_headers`]): shard
    /// placement by normalized relative path, codec-implied keys, dtypes, shapes, `rate_n`, and
    /// ragged `groups`, with no undeclared tensors.
    ///
    /// # Safety
    ///
    /// This memory-maps every manifest-declared shard. The caller must guarantee that no process truncates or writes
    /// those files while the returned value (or any slice borrowed from it) is alive; otherwise
    /// reads are undefined behavior.
    #[allow(unsafe_code)]
    pub unsafe fn open_manifest(dir: &Path, manifest: &Manifest) -> Result<Self> {
        let files: Vec<PathBuf> = manifest_shard_names(manifest)
            .into_iter()
            .map(|n| dir.join(n))
            .collect();
        // SAFETY: forwarded to the caller by this function's `# Safety` contract.
        let store = unsafe { Self::open_files(dir, files)? };
        store.reconcile_with_manifest(manifest)?;
        Ok(store)
    }

    /// Two-way reconciliation of every mapped tensor header with the **Manifest** declarations.
    pub fn reconcile_with_manifest(&self, manifest: &Manifest) -> Result<()> {
        use crate::reconcile::{reconcile_headers, shard_key, HeaderEntry};
        let mut headers = HashMap::with_capacity(self.tensors.len());
        for (name, d) in &self.tensors {
            headers.insert(
                name.clone(),
                HeaderEntry {
                    shard: shard_key(&self.dir, &self.files[d.file_index])?,
                    dtype: d.dtype_name.clone(),
                    shape: d.shape.clone(),
                },
            );
        }
        reconcile_headers(manifest, &headers)
    }

    /// Open an explicit ordered list of Safetensors shard files.
    ///
    /// # Safety
    ///
    /// This memory-maps every file in `files`. The caller must guarantee that no process truncates or writes
    /// those files while the returned value (or any slice borrowed from it) is alive; otherwise
    /// reads are undefined behavior.
    #[allow(unsafe_code)]
    pub unsafe fn open_files(dir: &Path, files: Vec<PathBuf>) -> Result<Self> {
        let mut maps = Vec::with_capacity(files.len());
        let mut tensors = HashMap::new();

        for (file_index, path) in files.iter().enumerate() {
            // SAFETY: forwarded to the caller by this function's `# Safety` contract.
            let map = unsafe { MmapFile::open(path)? };
            let bytes = map.as_bytes();
            if bytes.len() < 8 {
                return Err(FormatError::Contract(format!(
                    "{}: safetensors file too short ({} B)",
                    path.display(),
                    bytes.len()
                )));
            }
            let hlen_bytes: [u8; 8] = bytes[..8]
                .try_into()
                .map_err(|_| FormatError::Contract("failed to read 8-byte header length".into()))?;
            let header_len = u64::from_le_bytes(hlen_bytes);
            let (hdr_end, _) = checked_tensor_range(bytes.len(), header_len, 0, 0)?;
            let hdr: Value = serde_json::from_slice(&bytes[8..hdr_end])?;
            let obj = hdr.as_object().ok_or_else(|| {
                FormatError::Contract(format!(
                    "{}: safetensors header is not a JSON object",
                    path.display()
                ))
            })?;

            let data_len = (bytes.len() - hdr_end) as u64;
            let mut spans: Vec<(u64, u64, &str)> = Vec::new();
            for (name, val) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype_name = val
                    .get("dtype")
                    .and_then(Value::as_str)
                    .ok_or_else(|| FormatError::Contract(format!("tensor {name} missing dtype")))?
                    .to_string();
                let elem_bytes = safetensors_dtype_elem_bytes(&dtype_name).ok_or_else(|| {
                    FormatError::Contract(format!("tensor {name} unsupported dtype '{dtype_name}'"))
                })?;
                let shape_arr = val
                    .get("shape")
                    .and_then(Value::as_array)
                    .ok_or_else(|| FormatError::Contract(format!("tensor {name} missing shape")))?;
                let mut shape = Vec::with_capacity(shape_arr.len());
                let mut numel: usize = 1;
                for dim in shape_arr {
                    let d_u64 = dim.as_u64().ok_or_else(|| {
                        FormatError::Contract(format!(
                            "tensor {name} has negative or non-integer shape dimension"
                        ))
                    })?;
                    let d = usize::try_from(d_u64).map_err(|_| {
                        FormatError::Contract(format!(
                            "tensor {name} shape dimension {d_u64} overflows usize"
                        ))
                    })?;
                    numel = numel.checked_mul(d).ok_or_else(|| {
                        FormatError::Contract(format!("tensor {name} shape element count overflow"))
                    })?;
                    shape.push(d);
                }
                let expected_bytes = numel.checked_mul(elem_bytes).ok_or_else(|| {
                    FormatError::Contract(format!("tensor {name} byte size overflow"))
                })?;
                let offs = val
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        FormatError::Contract(format!("tensor {name} missing data_offsets"))
                    })?;
                if offs.len() != 2 {
                    return Err(FormatError::Contract(format!(
                        "tensor {name} data_offsets must have length 2"
                    )));
                }
                let o0 = offs[0].as_u64().ok_or_else(|| {
                    FormatError::Contract(format!("tensor {name} invalid or negative start offset"))
                })?;
                let o1 = offs[1].as_u64().ok_or_else(|| {
                    FormatError::Contract(format!("tensor {name} invalid or negative end offset"))
                })?;
                let (start, end) = checked_tensor_range(bytes.len(), header_len, o0, o1)?;
                let actual_bytes = end - start;
                if actual_bytes != expected_bytes {
                    return Err(FormatError::Contract(format!(
                        "tensor {name} byte len {actual_bytes} != expected {expected_bytes} ({dtype_name} shape={shape:?})"
                    )));
                }

                if tensors.contains_key(name) {
                    return Err(FormatError::Contract(format!(
                        "duplicate tensor {name:?} across safetensors shards (shard {})",
                        path.display()
                    )));
                }
                spans.push((o0, o1, name.as_str()));
                tensors.insert(
                    name.clone(),
                    TensorDescriptor {
                        dtype_name,
                        shape,
                        file_index,
                        start,
                        end,
                    },
                );
            }
            validate_contiguous_spans(path, &mut spans, data_len)?;
            maps.push(map);
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            files,
            maps,
            tensors,
        })
    }

    /// Root directory passed to [`Self::open_manifest`].
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Ordered shard file paths.
    pub fn files(&self) -> &[PathBuf] {
        &self.files
    }

    /// Number of indexed tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether zero tensors were indexed.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Look up tensor descriptor by name.
    pub fn descriptor(&self, name: &str) -> Option<&TensorDescriptor> {
        self.tensors.get(name)
    }

    /// Zero-copy raw byte slice for `name`.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| FormatError::Contract(format!("tensor '{name}' not found")))?;
        Ok(&self.maps[info.file_index].as_bytes()[info.start..info.end])
    }

    /// Iterate zero-copy `(name, descriptor, raw_bytes)` views across all mapped shards.
    pub fn iter_tensors(&self) -> impl Iterator<Item = (&str, &TensorDescriptor, &[u8])> {
        self.tensors.iter().map(|(name, desc)| {
            let slice = &self.maps[desc.file_index].as_bytes()[desc.start..desc.end];
            (name.as_str(), desc, slice)
        })
    }

    /// Unmap each uploaded shard before asking Linux to reclaim its cached pages.
    /// A rejected cache hint must not prevent release of the remaining shards.
    pub fn release_uploaded(self) {
        for map in self.maps {
            map.release();
        }
    }

    /// Hint that shard `file_index` is no longer needed while keeping it mapped.
    pub fn advise_dontneed_shard(&self, file_index: usize) -> Result<()> {
        let map = self.maps.get(file_index).ok_or_else(|| {
            FormatError::Contract(format!("shard index {file_index} out of range"))
        })?;
        map.advise_dontneed_range(0, map.as_bytes().len() as u64)?;
        Ok(())
    }
}

#[cfg(test)]
#[allow(unsafe_code)] // test-owned scratch files are never modified while mapped
mod tests {
    use super::*;

    fn write_raw(dir: &Path, name: &str, hdr_json: &str, data_len: usize) -> PathBuf {
        let p = dir.join(name);
        let hb = hdr_json.as_bytes();
        let mut blob = Vec::with_capacity(8 + hb.len() + data_len);
        blob.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        blob.extend_from_slice(hb);
        blob.resize(blob.len() + data_len, 0u8);
        std::fs::write(&p, blob).unwrap();
        p
    }

    #[test]
    fn safetensors_enforces_contiguous_non_overlapping_byte_spans() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/ref_audit")
            .join(format!("assets_st_spans_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let open_one = |name: &str, hdr: &str, data_len: usize| {
            let p = write_raw(&dir, name, hdr, data_len);
            // SAFETY: test-owned file is unmodified while mapped.
            unsafe { SafetensorsStore::open_files(&dir, vec![p]) }
        };

        // Valid contiguous partition + valid 0-byte tensor placements at start/middle/end.
        assert!(open_one(
            "ok.safetensors",
            r#"{"z0":{"dtype":"BF16","shape":[0],"data_offsets":[0,0]},"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"z1":{"dtype":"BF16","shape":[0],"data_offsets":[2,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]},"z2":{"dtype":"BF16","shape":[0],"data_offsets":[4,4]}}"#,
            4
        )
        .is_ok());

        // Overlap: [0, 2] + [0, 2] with data_len = 4
        let err = open_one(
            "overlap.safetensors",
            r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
            4,
        )
        .unwrap_err();
        assert!(err.to_string().contains("overlapping"), "{err}");

        // Interior 0-byte tensor strictly inside [0, 4] at [2, 2] fails as overlap.
        let err = open_one(
            "zero_inside.safetensors",
            r#"{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"z":{"dtype":"BF16","shape":[0],"data_offsets":[2,2]}}"#,
            4,
        )
        .unwrap_err();
        assert!(err.to_string().contains("overlapping"), "{err}");

        // Gap: [0, 2] + [4, 6] with data_len = 6
        let err = open_one(
            "gap.safetensors",
            r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]}}"#,
            6,
        )
        .unwrap_err();
        assert!(err.to_string().contains("gap"), "{err}");

        // Leading gap: [2, 4] with data_len = 4
        let err = open_one(
            "lead_gap.safetensors",
            r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}"#,
            4,
        )
        .unwrap_err();
        assert!(err.to_string().contains("gap"), "{err}");

        // Trailing unreferenced bytes: [0, 2] with data_len = 4
        let err = open_one(
            "trailing.safetensors",
            r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
            4,
        )
        .unwrap_err();
        assert!(err.to_string().contains("trailing"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_manifest_loads_minimal_checkpoint_bin_shard() {
        let ckpt_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../format/vectors/minimal_checkpoint");
        let manifest = erallm_format::open_checkpoint(&ckpt_dir)
            .expect("minimal_checkpoint manifest must validate");
        // SAFETY: checked-in conformance vector files are immutable during test execution.
        let store = unsafe { SafetensorsStore::open_manifest(&ckpt_dir, &manifest) }.expect(
            "SafetensorsStore::open_manifest must open minimal_checkpoint weights_00001.bin",
        );
        assert_eq!(store.len(), 3);
        assert_eq!(
            store.tensor_bytes("layers.0.proj.trellis").unwrap().len(),
            8192
        );
        assert_eq!(store.tensor_bytes("layers.0.proj.suh").unwrap().len(), 256);
        assert_eq!(store.tensor_bytes("layers.0.proj.svh").unwrap().len(), 256);
    }

    #[test]
    fn open_manifest_rejects_cross_shard_duplicates_and_dummy_non_safetensors_extensions() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/ref_audit")
            .join(format!("assets_r2_ext_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let aff_hdr = r#"{"x.weight":{"dtype":"U32","shape":[2,4],"data_offsets":[0,32]},"x.scales":{"dtype":"BF16","shape":[2,1],"data_offsets":[32,36]},"x.biases":{"dtype":"BF16","shape":[2,1],"data_offsets":[36,40]}}"#;
        let raw_hdr = r#"{"x.weight":{"dtype":"U32","shape":[2,4],"data_offsets":[0,32]}}"#;

        for (tag, aff_shard, raw_shard) in [
            ("raw_bin", "affine.safetensors", "raw.bin"),
            ("raw_upper", "affine.safetensors", "raw.SAFETENSORS"),
            ("both_bin", "affine.bin", "raw.bin"),
        ] {
            let sub = root.join(tag);
            std::fs::create_dir_all(&sub).unwrap();
            write_raw(&sub, aff_shard, aff_hdr, 40);
            write_raw(&sub, raw_shard, raw_hdr, 32);
            let manifest: Manifest = serde_json::from_value(serde_json::json!({
                "format": "erallm-checkpoint",
                "format_version": 1,
                "architecture": {"id": "qwen4_moe", "num_layers": 1, "hidden_size": 32, "topology": {}},
                "codecs": {"affine": {}, "raw": {}},
                "eos_token_ids": [1],
                "aux_containers": {},
                "tensors": {
                    "x": {"codec": "affine", "bits": 4, "group_size": 32, "shape": [2, 32], "shard": aff_shard},
                    "x.weight": {"codec": "raw", "dtype": "U32", "shape": [2, 4], "shard": raw_shard}
                }
            }))
            .unwrap();
            // SAFETY: test-owned files are unmodified while mapped.
            let err = unsafe { SafetensorsStore::open_manifest(&sub, &manifest) }
                .expect_err(&format!("{tag}: cross-shard duplicate must fail"));
            let msg = err.to_string();
            assert!(
                msg.contains("duplicate tensor") && msg.contains("x.weight"),
                "{tag}: unexpected error `{msg}`"
            );
        }

        // Non-safetensors dummy shard (`raw.bin` = b"NOT_ST") also fails closed in open_manifest.
        let dummy_dir = root.join("dummy_bin");
        std::fs::create_dir_all(&dummy_dir).unwrap();
        std::fs::write(dummy_dir.join("raw.bin"), b"NOT_ST").unwrap();
        let dummy_manifest: Manifest = serde_json::from_value(serde_json::json!({
            "format": "erallm-checkpoint",
            "format_version": 1,
            "architecture": {"id": "qwen4_moe", "num_layers": 1, "hidden_size": 32, "topology": {}},
            "codecs": {"raw": {}},
            "eos_token_ids": [1],
            "aux_containers": {},
            "tensors": {
                "a": {"codec": "raw", "dtype": "BF16", "shape": [1], "shard": "raw.bin"}
            }
        }))
        .unwrap();
        // SAFETY: test-owned file is unmodified while mapped.
        let dummy_err = unsafe { SafetensorsStore::open_manifest(&dummy_dir, &dummy_manifest) }
            .expect_err("dummy raw.bin must fail closed");
        assert!(dummy_err.to_string().contains("too short"), "{dummy_err}");

        let _ = std::fs::remove_dir_all(&root);
    }
}
