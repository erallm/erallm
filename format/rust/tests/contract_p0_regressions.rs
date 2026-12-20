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

fn write_raw_safetensors(path: &Path, hdr_json: &str, data_len: usize) {
    let mut hb = hdr_json.as_bytes().to_vec();
    while !hb.len().is_multiple_of(8) {
        hb.push(b' ');
    }
    let mut raw = (hb.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(&hb);
    raw.resize(raw.len() + data_len, 0u8);
    fs::write(path, raw).expect("write raw st");
}

#[test]
fn r1_rejects_huge_shapes_overlap_gaps_trailing_bytes_cross_shard_dups_and_missing_ple_aux() {
    // 1. Finding 1 parity: huge shape dimensions fail fast (u64 / checked_mul overflow).
    let d_huge = ScratchDir::from_minimal("r1_huge_shape");
    let shard = d_huge.path().join("model-00001-of-00001.safetensors");
    fs::remove_file(d_huge.path().join("weights_00001.bin")).expect("rm");
    let mut m = read_m(d_huge.path());
    m["tensors"] = json!({
        "a": {"codec": "raw", "dtype": "BF16", "shape": [1], "shard": "model-00001-of-00001.safetensors"}
    });
    write_m(d_huge.path(), &m);
    for huge_hdr in [
        r#"{"a":{"dtype":"BF16","shape":[1000000000,1000000000,1000000000],"data_offsets":[0,2]}}"#,
        r#"{"a":{"dtype":"BF16","shape":[18446744073709551615,2],"data_offsets":[0,2]}}"#,
    ] {
        write_raw_safetensors(&shard, huge_hdr, 2);
        let t0 = std::time::Instant::now();
        assert!(open_checkpoint(d_huge.path()).is_err());
        assert!(t0.elapsed().as_millis() < 50);
    }

    // 2. Finding 2: global offset coverage & disjointness (overlap, gap, trailing, leading gap).
    let d_off = ScratchDir::from_minimal("r1_offsets");
    fs::remove_file(d_off.path().join("weights_00001.bin")).expect("rm");
    let s_off = d_off.path().join("s.safetensors");
    let mut m_two = read_m(d_off.path());
    m_two["tensors"] = json!({
        "a": {"codec": "raw", "dtype": "BF16", "shape": [1], "shard": "s.safetensors"},
        "b": {"codec": "raw", "dtype": "BF16", "shape": [1], "shard": "s.safetensors"}
    });
    write_m(d_off.path(), &m_two);

    // Control: contiguous [0, 2] + [2, 4] with data_len = 4 passes.
    write_raw_safetensors(
        &s_off,
        r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}"#,
        4,
    );
    assert!(open_checkpoint(d_off.path()).is_ok());

    // (a) Overlapping intervals [0, 2] + [0, 2] with data_len = 4 must fail.
    write_raw_safetensors(
        &s_off,
        r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
        4,
    );
    let err = open_checkpoint(d_off.path()).expect_err("overlap");
    assert!(err.to_string().contains("overlapping"), "{err}");

    // (b) Gap [0, 2] + [4, 6] with data_len = 6 must fail.
    write_raw_safetensors(
        &s_off,
        r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]}}"#,
        6,
    );
    let err = open_checkpoint(d_off.path()).expect_err("gap");
    assert!(err.to_string().contains("gap"), "{err}");

    // (c) Trailing unreferenced bytes [0, 2] + [2, 4] with data_len = 6 must fail.
    write_raw_safetensors(
        &s_off,
        r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}"#,
        6,
    );
    let err = open_checkpoint(d_off.path()).expect_err("trailing");
    assert!(err.to_string().contains("trailing"), "{err}");

    // (d) Leading gap [2, 4] + [4, 6] with data_len = 6 must fail.
    write_raw_safetensors(
        &s_off,
        r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[4,6]}}"#,
        6,
    );
    let err = open_checkpoint(d_off.path()).expect_err("leading gap");
    assert!(err.to_string().contains("gap"), "{err}");

    // 3. Finding 3: cross-shard duplicate physical tensor key `x.weight` across affine and raw shards.
    let d_dup = ScratchDir::from_minimal("r1_cross_shard_dup");
    fs::remove_file(d_dup.path().join("weights_00001.bin")).expect("rm");
    let aff_shard = d_dup.path().join("affine.safetensors");
    let raw_shard = d_dup.path().join("raw.safetensors");
    // affine `x` shape [2, 32] bits=4 group_size=32 => x.weight U32 [2, 4] (32B), scales/biases BF16 [2, 1] (4B each)
    write_raw_safetensors(
        &aff_shard,
        r#"{"x.weight":{"dtype":"U32","shape":[2,4],"data_offsets":[0,32]},"x.scales":{"dtype":"BF16","shape":[2,1],"data_offsets":[32,36]},"x.biases":{"dtype":"BF16","shape":[2,1],"data_offsets":[36,40]}}"#,
        40,
    );
    write_raw_safetensors(
        &raw_shard,
        r#"{"x.weight":{"dtype":"U32","shape":[2,4],"data_offsets":[0,32]}}"#,
        32,
    );
    let mut m_dup = read_m(d_dup.path());
    m_dup["tensors"] = json!({
        "x": {"codec": "affine", "bits": 4, "group_size": 32, "shape": [2, 32], "shard": "affine.safetensors"},
        "x.weight": {"codec": "raw", "dtype": "U32", "shape": [2, 4], "shard": "raw.safetensors"}
    });
    write_m(d_dup.path(), &m_dup);
    let err = open_checkpoint(d_dup.path()).expect_err("cross-shard duplicate x.weight");
    let msg = err.to_string();
    assert!(
        msg.contains("duplicate tensor key")
            && msg.contains("x.weight")
            && msg.contains("affine.safetensors")
            && msg.contains("raw.safetensors"),
        "{msg}"
    );

    // Same-shard alias (`x` affine + `x.weight` raw in the same shard) must also fail.
    m_dup["tensors"]["x.weight"]["shard"] = json!("affine.safetensors");
    write_m(d_dup.path(), &m_dup);
    assert!(open_checkpoint(d_dup.path()).is_err());

    // 4. Finding 4: removing `aux_containers.ple` when `ple_layer_ids` is non-empty must fail.
    let d_ple = ScratchDir::from_minimal("r1_missing_ple_aux");
    let mut m_ple = read_m(d_ple.path());
    m_ple["aux_containers"]
        .as_object_mut()
        .expect("aux")
        .remove("ple");
    write_m(d_ple.path(), &m_ple);
    let err = open_checkpoint(d_ple.path()).expect_err("missing aux_containers.ple");
    assert!(err.to_string().contains("aux_containers.ple"), "{err}");

    // Disabling PLE (`ple_layer_ids: []`) allows empty `aux_containers`.
    m_ple["architecture"]["topology"]["ple_layer_ids"] = json!([]);
    write_m(d_ple.path(), &m_ple);
    assert!(open_checkpoint(d_ple.path()).is_ok());
}
