//! Fail-closed regression tests for the native v1 open path: single PLE EOS resolver,
//! `generation_config.json` EOS agreement, no integrity cache of any kind, symlink
//! and legacy-layout rejection, and the single PLE `weight_scale` authority.

use std::fs;
use std::sync::Arc;

use crate::checkpoint::{
    open_manifest, read_root_file, reconcile_ple_weight_scale, CheckpointConfig,
};
use crate::fixtures::{
    cleanup, minimal_checkpoint, qwen4_checkpoint, read_manifest, write_manifest,
};

fn err_text<T>(r: crate::Result<T>) -> String {
    match r {
        Ok(_) => panic!("expected an error"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn ple_eos_single_resolver_and_conflict() {
    let dir = qwen4_checkpoint("review_ple_eos");
    let mut m = read_manifest(&dir);
    let topo = m["architecture"]["topology"].as_object_mut().unwrap();
    topo.remove("ple_eos_token_id");
    topo.insert("eos_token_id".into(), serde_json::json!([248_044, 1]));
    write_manifest(&dir, &m);
    // A legacy topology `eos_token_id` (first entry) is accepted and canonicalized.
    let ckpt = CheckpointConfig::open(&dir).expect("legacy eos_token_id");
    assert_eq!(ckpt.ple_eos_token_id().unwrap(), 248_044);
    assert_eq!(ckpt.text_config()["ple_eos_token_id"], 248_044);

    // Both present and disagreeing: fail closed.
    m["architecture"]["topology"]["ple_eos_token_id"] = 7.into();
    write_manifest(&dir, &m);
    assert!(err_text(CheckpointConfig::open(&dir)).contains("conflicting PLE EOS"));

    // Out-of-vocabulary PLE EOS: fail closed.
    let topo = m["architecture"]["topology"].as_object_mut().unwrap();
    topo.remove("eos_token_id");
    topo.insert("ple_eos_token_id".into(), 999_999.into());
    write_manifest(&dir, &m);
    assert!(err_text(CheckpointConfig::open(&dir)).contains(">= vocab"));
    cleanup(&dir);
}

#[test]
fn generation_config_eos_must_match_manifest() {
    let dir = qwen4_checkpoint("review_gen_cfg");
    fs::write(
        dir.join("generation_config.json"),
        r#"{"eos_token_id": [248046, 248044]}"#,
    )
    .unwrap();
    assert!(CheckpointConfig::open(&dir).is_ok());
    fs::write(
        dir.join("generation_config.json"),
        r#"{"eos_token_id": 248044}"#,
    )
    .unwrap();
    assert!(err_text(CheckpointConfig::open(&dir)).contains("generation_config.json"));
    cleanup(&dir);
}

#[test]
fn reopen_detects_same_size_tamper_with_restored_mtime() {
    let dir = minimal_checkpoint("review_no_cache");
    assert!(open_manifest(&dir).is_ok());
    let ple = dir.join("ple_table.bin");
    let mtime = fs::metadata(&ple).unwrap().modified().unwrap();
    let mut raw = fs::read(&ple).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0x01;
    fs::write(&ple, &raw).unwrap();
    fs::File::options()
        .write(true)
        .open(&ple)
        .unwrap()
        .set_modified(mtime)
        .unwrap();
    // Same size and mtime: a stamp cache would have served the stale validation.
    assert!(err_text(open_manifest(&dir)).to_lowercase().contains("sha"));
    cleanup(&dir);
}

#[test]
fn reopen_after_ple_table_tamper_is_rejected_never_cached() {
    let dir = qwen4_checkpoint("review_reopen_tamper");
    // A validated handle held by the caller is the only reuse; it never shields later opens.
    let ckpt = Arc::new(CheckpointConfig::open(&dir).unwrap());
    fs::write(dir.join("ple_table.bin"), b"tampered").unwrap();
    assert!(ckpt.ple_path().is_some());
    assert!(err_text(open_manifest(&dir)).to_lowercase().contains("ple"));
    assert!(CheckpointConfig::open(&dir).is_err());
    // An explicitly passed Manifest derives a configuration without any by-path reopen.
    assert!(CheckpointConfig::from_manifest(&dir, Arc::clone(ckpt.shared_manifest())).is_ok());
    cleanup(&dir);
}

#[cfg(unix)]
#[test]
fn legacy_files_and_symlinks_are_rejected() {
    use std::os::unix::fs::symlink;
    for legacy in ["q4_ple_spec1.bin", "q4_ple_spec1.json", "config.json"] {
        let dir = qwen4_checkpoint(&format!("review_legacy_{}", legacy.replace('.', "_")));
        // A dangling symlink still counts as a legacy entry.
        symlink(dir.join("does-not-exist"), dir.join(legacy)).unwrap();
        assert!(err_text(open_manifest(&dir)).contains(legacy), "{legacy}");
        cleanup(&dir);
    }

    let dir = qwen4_checkpoint("review_manifest_symlink");
    fs::rename(dir.join("manifest.json"), dir.join("real_manifest.json")).unwrap();
    symlink(dir.join("real_manifest.json"), dir.join("manifest.json")).unwrap();
    assert!(err_text(open_manifest(&dir)).contains("regular file"));

    fs::write(dir.join("tok_real.json"), b"{}").unwrap();
    symlink(dir.join("tok_real.json"), dir.join("tokenizer.json")).unwrap();
    assert!(err_text(read_root_file(&dir, "tokenizer.json")).contains("regular file"));
    assert!(read_root_file(&dir, "absent.json").unwrap().is_none());
    cleanup(&dir);
}

#[test]
fn ple_weight_scale_has_one_authority() {
    assert_eq!(reconcile_ple_weight_scale(1.0, None).unwrap(), 1.0);
    assert_eq!(
        reconcile_ple_weight_scale(1.0, Some(("BF16", &[0x80, 0x3f]))).unwrap(),
        1.0
    );
    assert_eq!(
        reconcile_ple_weight_scale(0.5, Some(("F32", &0.5f32.to_le_bytes()))).unwrap(),
        0.5
    );
    let msg = err_text(reconcile_ple_weight_scale(
        1.0,
        Some(("BF16", &[0x00, 0x40])),
    ));
    assert!(msg.contains("mismatch"), "{msg}");
    assert!(reconcile_ple_weight_scale(1.0, Some(("F16", &[0, 0x3c]))).is_err());
    assert!(reconcile_ple_weight_scale(1.0, Some(("BF16", &[0x80]))).is_err());
}

#[test]
fn ple_weight_scale_checks_every_enabled_layer_in_any_order() {
    use crate::checkpoint::{ple_weight_scale_key, reconcile_ple_weight_scales};
    const ONE: [u8; 4] = [0, 0, 0x80, 0x3f]; // 1.0f32
    const HALF: [u8; 4] = [0, 0, 0, 0x3f]; // 0.5f32
    fn lookup(layer3: &'static [u8]) -> impl FnMut(&str) -> Option<(&'static str, &'static [u8])> {
        move |k| {
            if k == ple_weight_scale_key(1) {
                Some(("F32", &ONE[..]))
            } else if k == ple_weight_scale_key(3) {
                Some(("F32", layer3))
            } else {
                None
            }
        }
    }
    // Layers 1 and 3 enabled (e.g. `ple_layer_ids = [4, 2]`): only layer 3 disagrees.
    let enabled = [false, true, false, true];
    assert_eq!(
        reconcile_ple_weight_scales(&enabled, 1.0, lookup(&ONE)).unwrap(),
        1.0
    );
    let msg = err_text(reconcile_ple_weight_scales(&enabled, 1.0, lookup(&HALF)));
    assert!(msg.contains("layer 3") && msg.contains("mismatch"), "{msg}");
    // Disabled layers are never consulted.
    assert!(reconcile_ple_weight_scales(&[false, false], 1.0, |_| Some(("U8", &[][..]))).is_ok());
}
