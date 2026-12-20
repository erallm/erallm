//! Shared Safetensors fixture builder for `format/rust` integration tests.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use erallm_format::{Manifest, CODEC_AFFINE, CODEC_RAW, CODEC_TRELLIS_W15};
use serde_json::{json, Map, Value};

fn dtype_bytes(dtype: &str) -> usize {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => 1,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "F32" | "I32" | "U32" => 4,
        "F64" | "I64" | "U64" => 8,
        other => panic!("unsupported dtype in test fixture: {other}"),
    }
}

/// Write valid zero-filled Safetensors shard files matching every tensor in `manifest`.
pub fn write_manifest_safetensors_shards(dir: &Path, manifest: &Manifest) {
    let mut per_shard: BTreeMap<String, Vec<(String, String, Vec<usize>)>> = BTreeMap::new();
    for (name, t) in &manifest.tensors {
        match t.codec.as_str() {
            CODEC_RAW => {
                let shard = t.shard.as_ref().expect("raw shard").clone();
                let dtype = t.dtype.as_ref().expect("raw dtype").clone();
                per_shard
                    .entry(shard)
                    .or_default()
                    .push((name.clone(), dtype, t.shape.clone()));
            }
            CODEC_AFFINE => {
                let shard = t.shard.as_ref().expect("affine shard").clone();
                let bits = usize::from(t.bits.expect("affine bits"));
                let gs = t.group_size.expect("affine group_size");
                let (&in_d, lead) = t.shape.split_last().expect("affine shape");
                let mut w_shape = lead.to_vec();
                w_shape.push((in_d * bits) / 32);
                let mut sb_shape = lead.to_vec();
                sb_shape.push(in_d / gs);
                let entries = per_shard.entry(shard).or_default();
                entries.push((format!("{name}.weight"), "U32".to_string(), w_shape));
                entries.push((
                    format!("{name}.scales"),
                    "BF16".to_string(),
                    sb_shape.clone(),
                ));
                entries.push((format!("{name}.biases"), "BF16".to_string(), sb_shape));
            }
            CODEC_TRELLIS_W15 => {
                if let Some(groups) = &t.groups {
                    let (out_d, in_d) = (t.shape[1], t.shape[2]);
                    let (in_t, out_t) = (in_d / 16, out_d / 16);
                    for g in groups {
                        let stem = format!("{name}.g{}", g.group_id);
                        let entries = per_shard.entry(g.shard.clone()).or_default();
                        entries.push((
                            format!("{stem}.trellis"),
                            "U16".to_string(),
                            vec![g.count, in_t, out_t, g.rate_n],
                        ));
                        entries.push((
                            format!("{stem}.suh"),
                            "F16".to_string(),
                            vec![g.count, in_d],
                        ));
                        entries.push((
                            format!("{stem}.svh"),
                            "F16".to_string(),
                            vec![g.count, out_d],
                        ));
                    }
                } else {
                    let shard = t.shard.as_ref().expect("trellis shard").clone();
                    let rate_n = t.rate_n.expect("trellis rate_n");
                    let (out_d, in_d) = (t.shape[0], t.shape[1]);
                    let entries = per_shard.entry(shard).or_default();
                    entries.push((
                        format!("{name}.trellis"),
                        "U16".to_string(),
                        vec![in_d / 16, out_d / 16, rate_n],
                    ));
                    entries.push((format!("{name}.suh"), "F16".to_string(), vec![in_d]));
                    entries.push((format!("{name}.svh"), "F16".to_string(), vec![out_d]));
                }
            }
            other => panic!("unsupported codec in test fixture: {other}"),
        }
    }

    for (shard_rel, entries) in per_shard {
        let mut hdr = Map::new();
        let mut off = 0usize;
        for (key, dtype, shape) in entries {
            let numel: usize = shape.iter().product();
            let nbytes = numel * dtype_bytes(&dtype);
            hdr.insert(
                key,
                json!({"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}),
            );
            off += nbytes;
        }
        let mut hb = serde_json::to_vec(&Value::Object(hdr)).expect("serialize st header");
        while !hb.len().is_multiple_of(8) {
            hb.push(b' ');
        }
        let mut raw = (hb.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(&hb);
        raw.resize(raw.len() + off, 0u8);
        let path = dir.join(shard_rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create shard parent");
        }
        fs::write(path, raw).expect("write safetensors fixture");
    }
}
