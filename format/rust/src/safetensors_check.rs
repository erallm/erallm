//! Checkpoint directory layout, legacy naming, `generation_config.json` EOS parity,
//! and `.safetensors` header / `__metadata__` validation.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use serde_json::{Map, Value};

use crate::{
    EncodedTensorSpec, FormatError, Manifest, Result, UniqueJson, CODEC_AFFINE, CODEC_RAW,
    CODEC_TRELLIS_W15,
};

const LEGACY_TOKEN: &str = concat!("spec", "1");
const LEGACY_METADATA_FILES: [&str; 4] = [
    "config.json",
    "model.safetensors.index.json",
    concat!("q4_ple_", "spec", "1.bin"),
    concat!("q4_ple_", "spec", "1.json"),
];
const GENERATION_CONFIG_FILE: &str = "generation_config.json";
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 256 * 1024 * 1024;
const TILE: usize = 16;

pub(crate) fn contains_legacy_name(text: &str) -> bool {
    text.to_ascii_lowercase().contains(LEGACY_TOKEN)
}

pub(crate) fn reject_legacy_name(text: &str, label: &str) -> Result<()> {
    if contains_legacy_name(text) {
        return Err(FormatError::Contract(format!(
            "{label}: forbidden legacy identifier in `{text}`"
        )));
    }
    Ok(())
}

pub(crate) fn reject_legacy_in_value(val: &Value, label: &str) -> Result<()> {
    match val {
        Value::String(s) => reject_legacy_name(s, label),
        Value::Array(arr) => {
            for (i, item) in arr.iter().enumerate() {
                reject_legacy_in_value(item, &format!("{label}[{i}]"))?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for (k, v) in map {
                reject_legacy_name(k, &format!("{label} key"))?;
                reject_legacy_in_value(v, &format!("{label}.{k}"))?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

pub(crate) fn validate_checkpoint_dir_layout(dir: &Path) -> Result<()> {
    for legacy in LEGACY_METADATA_FILES {
        if fs::symlink_metadata(dir.join(legacy)).is_ok() {
            return Err(FormatError::Contract(format!(
                "legacy sidecar `{legacy}` is forbidden in native erallm-checkpoint v1"
            )));
        }
    }
    Ok(())
}

fn strict_u32(val: &Value, label: &str) -> Result<u32> {
    val.as_u64()
        .and_then(|x| u32::try_from(x).ok())
        .ok_or_else(|| FormatError::Contract(format!("{label} must be a strict u32 integer")))
}

pub(crate) fn validate_generation_config_eos(dir: &Path, expected_eos: &[u32]) -> Result<()> {
    let path = dir.join(GENERATION_CONFIG_FILE);
    let meta = match fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(FormatError::Io(e)),
    };
    if !meta.file_type().is_file() {
        return Err(FormatError::Contract(format!(
            "{GENERATION_CONFIG_FILE}: must be a regular file (symlinks rejected)"
        )));
    }
    let raw = fs::read_to_string(&path)?;
    let _ = serde_json::from_str::<UniqueJson>(&raw)?;
    let val: Value = serde_json::from_str(&raw)?;
    let Some(obj) = val.as_object() else {
        return Err(FormatError::Contract(format!(
            "{GENERATION_CONFIG_FILE}: root must be a JSON object"
        )));
    };
    let ids = match obj.get("eos_token_id") {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|x| strict_u32(x, "generation_config.json eos_token_id[]"))
            .collect::<Result<Vec<u32>>>()?,
        Some(v) => vec![strict_u32(v, "generation_config.json eos_token_id")?],
    };
    if ids != expected_eos {
        return Err(FormatError::Contract(format!(
            "{GENERATION_CONFIG_FILE} eos_token_id {ids:?} != manifest.eos_token_ids {expected_eos:?}"
        )));
    }
    Ok(())
}

fn safetensors_dtype_bytes(dtype: &str) -> Option<u64> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => Some(1),
        "F16" | "BF16" | "I16" | "U16" => Some(2),
        "F32" | "I32" | "U32" => Some(4),
        "F64" | "I64" | "U64" => Some(8),
        _ => None,
    }
}

#[derive(Clone, Debug)]
struct StEntry {
    dtype: String,
    shape: Vec<usize>,
}

type ShardHeaders = BTreeMap<String, BTreeMap<String, StEntry>>;
type ClaimedMap = BTreeMap<String, BTreeSet<String>>;

fn validate_st_metadata(rel: &str, entry_val: &Value) -> Result<()> {
    let Some(meta) = entry_val.as_object() else {
        return Err(FormatError::Contract(format!(
            "safetensors shard `{rel}` __metadata__ must be a JSON object"
        )));
    };
    for (mk, mv) in meta {
        let Some(mv_str) = mv.as_str() else {
            return Err(FormatError::Contract(format!(
                "safetensors shard `{rel}` __metadata__[{mk:?}] must be a string"
            )));
        };
        reject_legacy_name(mk, &format!("safetensors `{rel}` __metadata__ key"))?;
        reject_legacy_name(mv_str, &format!("safetensors `{rel}` __metadata__[{mk:?}]"))?;
    }
    Ok(())
}

fn parse_st_tensor_entry(
    rel: &str,
    tk: &str,
    meta: &Map<String, Value>,
    data_len: u64,
) -> Result<(StEntry, u64, u64)> {
    let Some(dt) = meta.get("dtype").and_then(Value::as_str) else {
        return Err(FormatError::Contract(format!(
            "safetensors shard `{rel}` tensor `{tk}` missing string dtype"
        )));
    };
    let Some(itemsize) = safetensors_dtype_bytes(dt) else {
        return Err(FormatError::Contract(format!(
            "safetensors shard `{rel}` tensor `{tk}` unsupported dtype '{dt}'"
        )));
    };
    let Some(raw_shape) = meta.get("shape").and_then(Value::as_array) else {
        return Err(FormatError::Contract(format!(
            "safetensors shard `{rel}` tensor `{tk}` invalid shape"
        )));
    };
    let mut shape = Vec::with_capacity(raw_shape.len());
    let mut elems: u64 = 1;
    for dim_val in raw_shape {
        let dim_u64 = dim_val.as_u64().ok_or_else(|| {
            FormatError::Contract(format!(
                "safetensors shard `{rel}` tensor `{tk}` invalid shape dim {dim_val}"
            ))
        })?;
        let dim_usize = usize::try_from(dim_u64).map_err(|_| {
            FormatError::Contract(format!(
                "safetensors shard `{rel}` tensor `{tk}` shape dim overflow"
            ))
        })?;
        elems = elems.checked_mul(dim_u64).ok_or_else(|| {
            FormatError::Contract(format!(
                "safetensors shard `{rel}` tensor `{tk}` element count overflow"
            ))
        })?;
        shape.push(dim_usize);
    }
    let Some(raw_offs) = meta.get("data_offsets").and_then(Value::as_array) else {
        return Err(FormatError::Contract(format!(
            "safetensors shard `{rel}` tensor `{tk}` invalid data_offsets"
        )));
    };
    if raw_offs.len() != 2 {
        return Err(FormatError::Contract(format!(
            "safetensors shard `{rel}` tensor `{tk}` data_offsets must have length 2"
        )));
    }
    let o0 = raw_offs[0].as_u64().ok_or_else(|| {
        FormatError::Contract(format!(
            "safetensors shard `{rel}` tensor `{tk}` invalid data_offsets[0]"
        ))
    })?;
    let o1 = raw_offs[1].as_u64().ok_or_else(|| {
        FormatError::Contract(format!(
            "safetensors shard `{rel}` tensor `{tk}` invalid data_offsets[1]"
        ))
    })?;
    if o1 < o0 || o1 > data_len {
        return Err(FormatError::Contract(format!(
            "safetensors shard `{rel}` tensor `{tk}` offsets [{o0}, {o1}] exceed data length {data_len}"
        )));
    }
    let expect_bytes = elems.checked_mul(itemsize).ok_or_else(|| {
        FormatError::Contract(format!(
            "safetensors shard `{rel}` tensor `{tk}` byte size overflow"
        ))
    })?;
    if o1 - o0 != expect_bytes {
        return Err(FormatError::Contract(format!(
            "safetensors shard `{rel}` tensor `{tk}` byte len {} != expected {expect_bytes}",
            o1 - o0
        )));
    }
    Ok((
        StEntry {
            dtype: dt.to_string(),
            shape,
        },
        o0,
        o1,
    ))
}

fn parse_safetensors_header(path: &Path, rel: &str) -> Result<BTreeMap<String, StEntry>> {
    let mut fh = File::open(path)?;
    let file_len = fh.metadata()?.len();
    if file_len < 8 {
        return Err(FormatError::Contract(format!(
            "safetensors shard `{rel}` truncated ({file_len} < 8 bytes)"
        )));
    }
    let mut len_buf = [0u8; 8];
    fh.read_exact(&mut len_buf)?;
    let n_bytes = u64::from_le_bytes(len_buf);
    if n_bytes == 0 || n_bytes > file_len - 8 || n_bytes > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(FormatError::Contract(format!(
            "safetensors shard `{rel}` invalid header length {n_bytes} (file_len={file_len})"
        )));
    }
    let mut raw_hdr = vec![0u8; n_bytes as usize];
    fh.read_exact(&mut raw_hdr)?;
    let hdr_str = std::str::from_utf8(&raw_hdr).map_err(|e| {
        FormatError::Contract(format!(
            "safetensors shard `{rel}` invalid UTF-8 header: {e}"
        ))
    })?;
    let _ = serde_json::from_str::<UniqueJson>(hdr_str)?;
    let val: Value = serde_json::from_str(hdr_str)?;
    let Some(obj) = val.as_object() else {
        return Err(FormatError::Contract(format!(
            "safetensors shard `{rel}` header must be a JSON object"
        )));
    };

    let data_len = file_len - 8 - n_bytes;
    let mut entries = BTreeMap::new();
    let mut spans: Vec<(u64, u64, &str)> = Vec::new();
    for (tk, entry_val) in obj {
        if tk == "__metadata__" {
            validate_st_metadata(rel, entry_val)?;
            continue;
        }
        reject_legacy_name(tk, &format!("safetensors `{rel}` tensor key"))?;
        let Some(meta) = entry_val.as_object() else {
            return Err(FormatError::Contract(format!(
                "safetensors shard `{rel}` tensor `{tk}` metadata must be an object"
            )));
        };
        let (entry, o0, o1) = parse_st_tensor_entry(rel, tk, meta, data_len)?;
        spans.push((o0, o1, tk.as_str()));
        entries.insert(tk.clone(), entry);
    }
    if entries.is_empty() {
        return Err(FormatError::Contract(format!(
            "safetensors shard `{rel}` contains 0 tensors"
        )));
    }
    spans.sort_unstable_by_key(|&(o0, o1, _)| (o0, o1));
    let mut cursor = 0u64;
    let mut prev_tk: Option<&str> = None;
    for &(o0, o1, tk) in &spans {
        if o0 < cursor {
            return Err(FormatError::Contract(format!(
                "safetensors shard `{rel}` overlapping tensor spans: `{}` overlaps `{tk}` at offset {o0} (prev end {cursor})",
                prev_tk.unwrap_or("<start>")
            )));
        }
        if o0 > cursor {
            return Err(FormatError::Contract(format!(
                "safetensors shard `{rel}` unmapped gap [{cursor}, {o0}) before `{tk}`"
            )));
        }
        cursor = o1;
        prev_tk = Some(tk);
    }
    if cursor != data_len {
        return Err(FormatError::Contract(format!(
            "safetensors shard `{rel}` trailing unindexed bytes: data end {cursor} != data length {data_len}"
        )));
    }
    Ok(entries)
}

fn expect_st_entry(
    parsed: &ShardHeaders,
    claimed: &mut ClaimedMap,
    shard: &str,
    key: &str,
    dtype: &str,
    shape: &[usize],
) -> Result<()> {
    let hdr = parsed.get(shard).ok_or_else(|| {
        FormatError::Contract(format!("internal error: shard `{shard}` not parsed"))
    })?;
    let Some(entry) = hdr.get(key) else {
        return Err(FormatError::Contract(format!(
            "safetensors shard `{shard}` missing manifest tensor key `{key}`"
        )));
    };
    if entry.dtype != dtype || entry.shape.as_slice() != shape {
        return Err(FormatError::Contract(format!(
            "`{key}` in `{shard}`: expected {dtype} {shape:?}, got {} {:?}",
            entry.dtype, entry.shape
        )));
    }
    if let Some(set) = claimed.get_mut(shard) {
        if !set.insert(key.to_string()) {
            return Err(FormatError::Contract(format!(
                "safetensors shard `{shard}` tensor key `{key}` claimed by multiple manifest entries"
            )));
        }
    }
    Ok(())
}

fn check_trellis_st(
    parsed: &ShardHeaders,
    claimed: &mut ClaimedMap,
    name: &str,
    t: &EncodedTensorSpec,
) -> Result<()> {
    if let Some(groups) = &t.groups {
        let (out_d, in_d) = (t.shape[1], t.shape[2]);
        let (in_t, out_t) = (in_d / TILE, out_d / TILE);
        for g in groups {
            if !g.shard.ends_with(".safetensors") {
                continue;
            }
            let hdr = &parsed[&g.shard];
            let g_stem = format!("{name}.g{}", g.group_id);
            let stem = if hdr.contains_key(&format!("{g_stem}.trellis")) {
                g_stem
            } else if groups.len() == 1
                && g.group_id == 0
                && hdr.contains_key(&format!("{name}.trellis"))
            {
                name.to_string()
            } else {
                return Err(FormatError::Contract(format!(
                    "safetensors shard `{}` missing ragged trellis tensor for `{name}` group {}",
                    g.shard, g.group_id
                )));
            };
            expect_st_entry(
                parsed,
                claimed,
                &g.shard,
                &format!("{stem}.trellis"),
                "U16",
                &[g.count, in_t, out_t, g.rate_n],
            )?;
            expect_st_entry(
                parsed,
                claimed,
                &g.shard,
                &format!("{stem}.suh"),
                "F16",
                &[g.count, in_d],
            )?;
            expect_st_entry(
                parsed,
                claimed,
                &g.shard,
                &format!("{stem}.svh"),
                "F16",
                &[g.count, out_d],
            )?;
        }
    } else if let Some(shard) = t.shard.as_deref().filter(|s| s.ends_with(".safetensors")) {
        let rate_n = t.rate_n.unwrap_or(0);
        let (out_d, in_d) = (t.shape[0], t.shape[1]);
        expect_st_entry(
            parsed,
            claimed,
            shard,
            &format!("{name}.trellis"),
            "U16",
            &[in_d / TILE, out_d / TILE, rate_n],
        )?;
        expect_st_entry(
            parsed,
            claimed,
            shard,
            &format!("{name}.suh"),
            "F16",
            &[in_d],
        )?;
        expect_st_entry(
            parsed,
            claimed,
            shard,
            &format!("{name}.svh"),
            "F16",
            &[out_d],
        )?;
    }
    Ok(())
}

fn check_affine_st(
    parsed: &ShardHeaders,
    claimed: &mut ClaimedMap,
    name: &str,
    t: &EncodedTensorSpec,
) -> Result<()> {
    let Some(shard) = t.shard.as_deref().filter(|s| s.ends_with(".safetensors")) else {
        return Ok(());
    };
    let bits = usize::from(t.bits.unwrap_or(0));
    let gs = t.group_size.unwrap_or(1);
    let (&in_d, lead) = t.shape.split_last().unwrap_or((&0, &[]));
    let total_bits = in_d.checked_mul(bits).ok_or_else(|| {
        FormatError::Contract(format!(
            "affine tensor `{name}`: cols {in_d} * bits {bits} overflow"
        ))
    })?;
    if !total_bits.is_multiple_of(32) {
        return Err(FormatError::Contract(format!(
            "affine tensor `{name}`: cols {in_d} * bits {bits} not divisible by 32"
        )));
    }
    let mut w_shape = lead.to_vec();
    w_shape.push(total_bits / 32);
    let mut sb_shape = lead.to_vec();
    sb_shape.push(in_d / gs);
    expect_st_entry(
        parsed,
        claimed,
        shard,
        &format!("{name}.weight"),
        "U32",
        &w_shape,
    )?;
    expect_st_entry(
        parsed,
        claimed,
        shard,
        &format!("{name}.scales"),
        "BF16",
        &sb_shape,
    )?;
    expect_st_entry(
        parsed,
        claimed,
        shard,
        &format!("{name}.biases"),
        "BF16",
        &sb_shape,
    )
}

pub(crate) fn validate_safetensors_shards(manifest: &Manifest, dir: &Path) -> Result<()> {
    let mut st_shards = BTreeSet::new();
    for t in manifest.tensors.values() {
        if let Some(s) = &t.shard {
            if s.ends_with(".safetensors") {
                st_shards.insert(s.clone());
            }
        }
        for g in t.groups.iter().flatten() {
            if g.shard.ends_with(".safetensors") {
                st_shards.insert(g.shard.clone());
            }
        }
    }
    if st_shards.is_empty() {
        return Ok(());
    }

    let mut parsed = BTreeMap::new();
    let mut claimed = BTreeMap::new();
    let mut seen_keys: BTreeMap<String, String> = BTreeMap::new();
    for rel in &st_shards {
        let hdr = parse_safetensors_header(&dir.join(rel), rel)?;
        for tk in hdr.keys() {
            if let Some(prev_shard) = seen_keys.insert(tk.clone(), rel.clone()) {
                return Err(FormatError::Contract(format!(
                    "duplicate tensor key `{tk}` across safetensors shards `{prev_shard}` and `{rel}`"
                )));
            }
        }
        parsed.insert(rel.clone(), hdr);
        claimed.insert(rel.clone(), BTreeSet::new());
    }

    for (name, t) in &manifest.tensors {
        match t.codec.as_str() {
            CODEC_TRELLIS_W15 => check_trellis_st(&parsed, &mut claimed, name, t)?,
            CODEC_AFFINE => check_affine_st(&parsed, &mut claimed, name, t)?,
            CODEC_RAW => {
                if let Some(shard) = t.shard.as_deref().filter(|s| s.ends_with(".safetensors")) {
                    let dtype = t.dtype.as_deref().unwrap_or("");
                    expect_st_entry(&parsed, &mut claimed, shard, name, dtype, &t.shape)?;
                }
            }
            _ => {}
        }
    }

    for (rel, hdr) in &parsed {
        let seen = &claimed[rel];
        if seen.len() != hdr.len() {
            let extra: Vec<&str> = hdr
                .keys()
                .map(String::as_str)
                .filter(|k| !seen.contains(*k))
                .take(5)
                .collect();
            return Err(FormatError::Contract(format!(
                "safetensors shard `{rel}` contains tensors not declared by the manifest: {extra:?}"
            )));
        }
    }
    Ok(())
}
