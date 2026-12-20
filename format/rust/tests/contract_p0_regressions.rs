//! P0 contract regressions (F02, F04, F05, F06): legacy sidecars & naming, EOS parity,
//! topology PLE / norm_convention bounds, Safetensors header & __metadata__ checks, and Q4PLES1 scales.

use std::fs;
use std::path::{Path, PathBuf};

use erallm_format::{crc32_ieee, hex_encode, open_checkpoint, sha256_bytes, Q4PLES1_HEADER_BYTES};
use serde_json::{json, Value};

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn from_minimal(tag: &str) -> Self {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dst = root
            .join("target/ref_audit/format_p0_tests")
            .join(format!("{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dst);
        fs::create_dir_all(&dst).expect("create scratch dir");
        for entry in fs::read_dir(root.join("format/vectors/minimal_checkpoint")).expect("read vec")
        {
            let p = entry.expect("entry").path();
            if p.is_file() {
                fs::copy(&p, dst.join(p.file_name().expect("name"))).expect("copy");
            }
        }
        Self(dst)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn read_m(dir: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(dir.join("manifest.json")).expect("read"))
        .expect("json")
}

fn write_m(dir: &Path, v: &Value) {
    fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(v).expect("ser"),
    )
    .expect("write");
}

#[test]
fn f02_rejects_legacy_sidecars_eos_conflict_and_legacy_names() {
    let leg = concat!("spec", "1");
    for sidecar in [
        "config.json".to_string(),
        "model.safetensors.index.json".to_string(),
        format!("q4_ple_{leg}.bin"),
        format!("q4_ple_{leg}.json"),
    ] {
        let d = ScratchDir::from_minimal(&format!("f02_{}", sidecar.replace('.', "_")));
        fs::write(d.path().join(&sidecar), "{}").expect("write");
        assert!(open_checkpoint(d.path()).is_err(), "sidecar {sidecar}");
    }

    let d = ScratchDir::from_minimal("f02_eos");
    fs::write(
        d.path().join("generation_config.json"),
        r#"{"eos_token_id":[99]}"#,
    )
    .expect("write");
    assert!(open_checkpoint(d.path()).is_err());
    fs::write(
        d.path().join("generation_config.json"),
        r#"{"eos_token_id":[248046,248044]}"#,
    )
    .expect("write");
    assert!(open_checkpoint(d.path()).is_ok());

    let d_key = ScratchDir::from_minimal("f02_keys");
    let mut m = read_m(d_key.path());
    m[format!("q4_ple_{leg}")] = json!({"version": 1});
    write_m(d_key.path(), &m);
    assert!(open_checkpoint(d_key.path()).is_err());

    let d_ck = ScratchDir::from_minimal("f02_codec_key");
    let mut m = read_m(d_ck.path());
    m["codecs"]["trellis-w15"][leg] = json!(true);
    write_m(d_ck.path(), &m);
    assert!(open_checkpoint(d_ck.path()).is_err());

    let d_fn = ScratchDir::from_minimal("f02_fname");
    let mut m = read_m(d_fn.path());
    fs::rename(
        d_fn.path().join("weights_00001.bin"),
        d_fn.path().join(format!("{leg}.bin")),
    )
    .expect("rename");
    m["tensors"]["layers.0.proj"]["shard"] = json!(format!("{leg}.bin"));
    write_m(d_fn.path(), &m);
    assert!(open_checkpoint(d_fn.path()).is_err());
}

#[test]
fn f04_rejects_invalid_ple_topology_and_norm_convention() {
    let base = ScratchDir::from_minimal("f04_base");
    let orig = read_m(base.path());

    for (tag, patch) in [
        ("ple_layer_0", json!({"ple_layer_ids": [0]})),
        ("ple_eos_neg", json!({"ple_eos_token_id": -1})),
        ("norm_unknown", json!({"norm_convention": "unknown"})),
        ("norm_null", json!({"norm_convention": null})),
    ] {
        let d = ScratchDir::from_minimal(tag);
        let mut m = orig.clone();
        for (k, v) in patch.as_object().expect("obj") {
            m["architecture"]["topology"][k] = v.clone();
        }
        write_m(d.path(), &m);
        assert!(open_checkpoint(d.path()).is_err(), "{tag}");
    }

    let d_missing = ScratchDir::from_minimal("f04_missing_ple_eos");
    let mut m = orig;
    m["architecture"]["topology"]
        .as_object_mut()
        .expect("topo")
        .remove("ple_eos_token_id");
    write_m(d_missing.path(), &m);
    assert!(open_checkpoint(d_missing.path()).is_err());
}

fn write_trellis_safetensors(path: &Path, scale_dtype: &str, codec_meta: &str) {
    let mut hdr = serde_json::Map::new();
    hdr.insert("__metadata__".into(), json!({"codec": codec_meta}));
    let mut off = 0usize;
    for (suf, dt, shape, elems) in [
        ("trellis", "U16", vec![8usize, 8, 64], 4096usize),
        ("suh", scale_dtype, vec![128], 128),
        ("svh", scale_dtype, vec![128], 128),
    ] {
        let nbytes = elems * 2;
        hdr.insert(
            format!("layers.0.proj.{suf}"),
            json!({"dtype": dt, "shape": shape, "data_offsets": [off, off + nbytes]}),
        );
        off += nbytes;
    }
    let mut hb = serde_json::to_vec(&Value::Object(hdr)).expect("ser");
    while !hb.len().is_multiple_of(8) {
        hb.push(b' ');
    }
    let mut raw = (hb.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(&hb);
    raw.resize(raw.len() + off, 0u8);
    fs::write(path, raw).expect("write st");
}

#[test]
fn f05_and_f06_reject_empty_shards_bad_safetensors_and_neg_mu_scale() {
    let d = ScratchDir::from_minimal("f05_empty_tensors");
    let mut m = read_m(d.path());
    m["tensors"] = json!({});
    write_m(d.path(), &m);
    assert!(open_checkpoint(d.path()).is_err());

    let d2 = ScratchDir::from_minimal("f05_st");
    let mut m2 = read_m(d2.path());
    let shard = d2.path().join("model-00001-of-00001.safetensors");
    fs::remove_file(d2.path().join("weights_00001.bin")).expect("rm");
    m2["tensors"]["layers.0.proj"]["shard"] = json!("model-00001-of-00001.safetensors");
    write_m(d2.path(), &m2);

    fs::write(&shard, b"").expect("write zero");
    assert!(open_checkpoint(d2.path()).is_err());

    write_trellis_safetensors(&shard, "F16", "trellis-w15");
    assert!(open_checkpoint(d2.path()).is_ok());

    write_trellis_safetensors(&shard, "BF16", "trellis-w15");
    assert!(open_checkpoint(d2.path()).is_err());

    write_trellis_safetensors(&shard, "F16", concat!("spec", "1"));
    assert!(open_checkpoint(d2.path()).is_err());

    // F06: negative mu_scale must be rejected identically by Rust erallm-format.
    let d3 = ScratchDir::from_minimal("f06_neg_mu");
    let ple_path = d3.path().join("ple_table.bin");
    let mut raw = fs::read(&ple_path).expect("read ple");
    let scale_off = Q4PLES1_HEADER_BYTES + 16 * (8 + 128);
    raw[scale_off..scale_off + 4].copy_from_slice(&(-1.0f32).to_le_bytes());
    let meta_end = Q4PLES1_HEADER_BYTES + 16 * (8 + 128 + 4 + 8);
    let crc = crc32_ieee(&raw[Q4PLES1_HEADER_BYTES..meta_end]);
    raw[56..60].copy_from_slice(&crc.to_le_bytes());
    fs::write(&ple_path, &raw).expect("write ple");
    let mut m3 = read_m(d3.path());
    m3["aux_containers"]["ple"]["sha256"] = json!(hex_encode(&sha256_bytes(&raw)));
    write_m(d3.path(), &m3);
    assert!(open_checkpoint(d3.path()).is_err());
}
