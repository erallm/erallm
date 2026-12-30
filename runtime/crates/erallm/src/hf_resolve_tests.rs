//! Unit tests for Hugging Face Hub snapshot resolution and materialization.

use super::*;
use erallm_runtime::fixtures;
use std::collections::HashMap;

fn env_from<'a>(pairs: &'a [(&'a str, String)]) -> impl Fn(&str) -> Option<String> + 'a {
    let map: HashMap<&str, String> = pairs.iter().cloned().collect();
    move |k| map.get(k).cloned()
}

fn write_snapshot(cache_root: &Path, org: &str, name: &str, commit: &str) -> PathBuf {
    let snap = cache_root
        .join(format!("models--{org}--{name}"))
        .join("snapshots")
        .join(commit);
    fs::create_dir_all(&snap).unwrap();
    fs::write(snap.join("manifest.json"), b"{}").unwrap();
    snap
}

fn write_ref(cache_root: &Path, org: &str, name: &str, ref_name: &str, commit: &str) {
    let refs = cache_root
        .join(format!("models--{org}--{name}"))
        .join("refs");
    fs::create_dir_all(&refs).unwrap();
    fs::write(refs.join(ref_name), format!("{commit}\n")).unwrap();
}

#[test]
fn parse_hf_ref_validates_segments_and_revisions() {
    let r = parse_hf_ref("erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw").unwrap();
    assert_eq!(r.org, "erallm-dev");
    assert_eq!(r.name, "Qwen4-35B-A3B-EraLLM-4.2bpw");
    assert_eq!(r.rev, None);

    let r = parse_hf_ref("erallm-dev/model:refs/tags/v1.0").unwrap();
    assert_eq!(r.rev, Some("refs/tags/v1.0"));

    for bad in [
        "/abs/dir",
        "./rel/dir",
        "../up/dir",
        "a/b/c",
        "plain",
        "org/repo:../escape",
        "org/repo:/leading",
        "org/repo:trailing/",
        "org/repo:",
        "-org/repo",
        "--local-dir/x",
        "org/-repo",
        "org/repo:--local-dir",
        "org/repo:-v1",
        r"C:\models\ckpt",
        "C:/models/ckpt",
        r"org\repo",
        r"org/repo\sub",
    ] {
        assert!(parse_hf_ref(bad).is_none(), "expected None for {bad}");
    }
}

#[test]
fn cache_lookup_hits_via_hf_hub_cache_and_hf_home() {
    let root = fixtures::scratch_dir("hf_resolve_cache_hit");
    let hub_cache = root.join("custom_hub");
    let snap_main = write_snapshot(&hub_cache, "erallm-dev", "demo", "commit_aaa");
    let refs_dir = hub_cache.join("models--erallm-dev--demo").join("refs");
    fs::create_dir_all(&refs_dir).unwrap();
    fs::write(refs_dir.join("main"), "commit_aaa\n").unwrap();

    let env = [("HF_HUB_CACHE", hub_cache.to_string_lossy().into_owned())];
    let resolved = resolve_model_ref_with(
        "erallm-dev/demo",
        |_| false,
        true,
        env_from(&env),
        |_, _| panic!("must not invoke downloader on cache hit"),
    )
    .unwrap();
    assert_eq!(resolved, snap_main);

    // HF_HOME -> $HF_HOME/hub precedence
    let hf_home = root.join("hf_home");
    let snap_home = write_snapshot(&hf_home.join("hub"), "erallm-dev", "home-model", "c123");
    write_ref(
        &hf_home.join("hub"),
        "erallm-dev",
        "home-model",
        "main",
        "c123",
    );
    let env_home = [("HF_HOME", hf_home.to_string_lossy().into_owned())];
    let resolved_home = resolve_model_ref_with(
        "erallm-dev/home-model",
        |_| false,
        true,
        env_from(&env_home),
        |_, _| panic!("must not invoke downloader on HF_HOME cache hit"),
    )
    .unwrap();
    assert_eq!(resolved_home, snap_home);

    fixtures::cleanup(&root);
}

#[test]
fn cache_lookup_resolves_explicit_refs_and_rejects_missing_rev() {
    let root = fixtures::scratch_dir("hf_resolve_refs");
    let hub = root.join("hub");
    let snap_main = write_snapshot(&hub, "erallm-dev", "m", "sha_main");
    let snap_v1 = write_snapshot(&hub, "erallm-dev", "m", "sha_v1");
    let refs_dir = hub.join("models--erallm-dev--m").join("refs");
    fs::create_dir_all(&refs_dir).unwrap();
    fs::write(refs_dir.join("main"), "sha_main\n").unwrap();
    fs::write(refs_dir.join("v1.0"), "sha_v1\n").unwrap();

    let env = [("HF_HUB_CACHE", hub.to_string_lossy().into_owned())];
    let got_v1 = resolve_model_ref_with(
        "erallm-dev/m:v1.0",
        |_| false,
        true,
        env_from(&env),
        |_, _| panic!("should hit cache"),
    )
    .unwrap();
    assert_eq!(got_v1, snap_v1);

    // Direct commit SHA matches snapshots/<sha>
    let got_sha = resolve_model_ref_with(
        "erallm-dev/m:sha_main",
        |_| false,
        true,
        env_from(&env),
        |_, _| panic!("should hit cache"),
    )
    .unwrap();
    assert_eq!(got_sha, snap_main);

    // Unknown explicit revision must NOT fall back to main snapshot
    let err = resolve_model_ref_with(
        "erallm-dev/m:v9.9",
        |_| false,
        true,
        env_from(&env),
        |_, _| panic!("offline must not download"),
    )
    .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("offline mode"), "{msg}");
    assert!(
        msg.contains("hf download erallm-dev/m --revision v9.9 --local-dir m"),
        "{msg}"
    );
    assert!(msg.contains("models--erallm-dev--m"), "{msg}");

    fixtures::cleanup(&root);
}

#[test]
fn cache_lookup_requires_refs_main_and_honors_xdg_home_precedence() {
    let root = fixtures::scratch_dir("hf_resolve_refs_xdg");
    let xdg = root.join("xdg");
    let xdg_hub = xdg.join("huggingface").join("hub");
    let _orphan = write_snapshot(&xdg_hub, "erallm-dev", "no-refs", "exp_snap");
    let env_xdg = [
        ("XDG_CACHE_HOME", xdg.to_string_lossy().into_owned()),
        (
            "HOME",
            root.join("unused_home").to_string_lossy().into_owned(),
        ),
    ];
    // Missing refs/main must NOT silently pick an unrelated experimental snapshot.
    let err = resolve_model_ref_with(
        "erallm-dev/no-refs",
        |_| false,
        true,
        env_from(&env_xdg),
        |_, _| panic!("offline must not download"),
    )
    .unwrap_err();
    assert!(err.to_string().contains("offline mode"), "{err}");

    // Once refs/main exists, XDG cache resolves cleanly.
    let snap_xdg = write_snapshot(&xdg_hub, "erallm-dev", "with-main", "main_sha");
    write_ref(&xdg_hub, "erallm-dev", "with-main", "main", "main_sha");
    let got = resolve_model_ref_with(
        "erallm-dev/with-main",
        |_| false,
        true,
        env_from(&env_xdg),
        |_, _| panic!("should hit XDG cache"),
    )
    .unwrap();
    assert_eq!(got, snap_xdg);

    // HOME/.cache/huggingface/hub fallback when higher vars unset.
    let home = root.join("user_home");
    let home_hub = home.join(".cache").join("huggingface").join("hub");
    let snap_home = write_snapshot(&home_hub, "erallm-dev", "from-home", "c999");
    write_ref(&home_hub, "erallm-dev", "from-home", "main", "c999");
    let env_home = [("HOME", home.to_string_lossy().into_owned())];
    let got_home = resolve_model_ref_with(
        "erallm-dev/from-home",
        |_| false,
        true,
        env_from(&env_home),
        |_, _| panic!("should hit HOME cache"),
    )
    .unwrap();
    assert_eq!(got_home, snap_home);

    // USERPROFILE/.cache/huggingface/hub fallback on Windows when HOME is unset.
    let profile = root.join("win_profile");
    let profile_hub = profile.join(".cache").join("huggingface").join("hub");
    let snap_profile = write_snapshot(&profile_hub, "erallm-dev", "from-profile", "c777");
    write_ref(&profile_hub, "erallm-dev", "from-profile", "main", "c777");
    let env_profile = [("USERPROFILE", profile.to_string_lossy().into_owned())];
    let got_profile = resolve_model_ref_with(
        "erallm-dev/from-profile",
        |_| false,
        true,
        env_from(&env_profile),
        |_, _| panic!("should hit USERPROFILE cache"),
    )
    .unwrap();
    assert_eq!(got_profile, snap_profile);

    fixtures::cleanup(&root);
}

#[cfg(unix)]
#[test]
fn materialize_hf_snapshot_converts_blob_symlinks_and_blocks_escape() {
    use std::os::unix::fs::symlink;

    let root = fixtures::scratch_dir("hf_resolve_materialize");
    let hub = root.join("hub");
    let repo_dir = hub.join("models--erallm-dev--sym-model");
    let blobs = repo_dir.join("blobs");
    let snap = repo_dir.join("snapshots").join("deadbeef1234");
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&snap).unwrap();
    let blob_manifest = blobs.join("blob_manifest_sha");
    fs::write(&blob_manifest, b"{\"format\":\"erallm-checkpoint\"}").unwrap();
    symlink("../../blobs/blob_manifest_sha", snap.join("manifest.json")).unwrap();
    write_ref(&hub, "erallm-dev", "sym-model", "main", "deadbeef1234");

    let env = [("HF_HUB_CACHE", hub.to_string_lossy().into_owned())];
    let materialized = resolve_model_ref_with(
        "erallm-dev/sym-model",
        |_| false,
        true,
        env_from(&env),
        |_, _| panic!("should materialize from cache"),
    )
    .unwrap();
    assert_ne!(materialized, snap);
    assert!(fs::symlink_metadata(materialized.join("manifest.json"))
        .unwrap()
        .file_type()
        .is_file());

    // Symlink escaping outside blobs/ must fail closed.
    let outside = root.join("outside_secret.txt");
    fs::write(&outside, b"nope").unwrap();
    symlink(&outside, snap.join("evil.bin")).unwrap();
    let err = materialize_hf_snapshot(&snap).unwrap_err();
    assert!(
        err.to_string().contains("outside repository blobs/"),
        "{err}"
    );

    fixtures::cleanup(&root);
}

#[test]
fn offline_env_blocks_download_and_missing_cli_gives_actionable_hint() {
    let root = fixtures::scratch_dir("hf_resolve_offline");
    let hub = root.join("empty_hub");
    let env_offline = [
        ("HF_HUB_CACHE", hub.to_string_lossy().into_owned()),
        ("HF_HUB_OFFLINE", "1".to_string()),
    ];
    let err = resolve_model_ref_with(
        "erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw",
        |_| false,
        false,
        env_from(&env_offline),
        |_, _| panic!("HF_HUB_OFFLINE=1 must not invoke downloader"),
    )
    .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("offline mode"), "{msg}");
    assert!(
        msg.contains("models--erallm-dev--Qwen4-35B-A3B-EraLLM-4.2bpw"),
        "{msg}"
    );
    assert!(
        msg.contains(
            "hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw"
        ),
        "{msg}"
    );

    let env_no_cli = [
        ("HF_HUB_CACHE", hub.to_string_lossy().into_owned()),
        ("PATH", root.join("no_bin").to_string_lossy().into_owned()),
    ];
    let err = resolve_model_ref_with(
        "erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw:v1.0",
        |_| false,
        false,
        env_from(&env_no_cli),
        |_, _| panic!("no hf cli on PATH"),
    )
    .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("neither `hf` nor `huggingface-cli`"), "{msg}");
    assert!(
        msg.contains(
            "hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw --revision v1.0 --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw"
        ),
        "{msg}"
    );

    fixtures::cleanup(&root);
}

#[cfg(unix)]
#[test]
fn hf_cli_delegation_verifies_manifest_and_returns_snapshot() {
    use std::os::unix::fs::PermissionsExt;

    let root = fixtures::scratch_dir("hf_resolve_cli_stub");
    let bin_dir = root.join("bin");
    let snap_dir = root.join("downloaded_snap");
    fs::create_dir_all(&bin_dir).unwrap();
    fs::create_dir_all(&snap_dir).unwrap();
    fs::write(snap_dir.join("manifest.json"), b"{}").unwrap();

    let stub = bin_dir.join("hf");
    let args_log = root.join("hf_args.txt");
    let script = format!(
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"{}\"\necho \"{}\"\n",
        args_log.display(),
        snap_dir.display()
    );
    fs::write(&stub, script).unwrap();
    fs::set_permissions(&stub, fs::Permissions::from_mode(0o755)).unwrap();

    let env = [
        (
            "HF_HUB_CACHE",
            root.join("empty_hub").to_string_lossy().into_owned(),
        ),
        ("PATH", bin_dir.to_string_lossy().into_owned()),
    ];
    let resolved = resolve_model_ref_with(
        "erallm-dev/demo:v2",
        |_| false,
        false,
        env_from(&env),
        download_via_hf_cli,
    )
    .unwrap();
    assert_eq!(resolved, snap_dir);
    let logged_args = fs::read_to_string(&args_log).unwrap();
    assert_eq!(
        logged_args.lines().collect::<Vec<_>>(),
        vec!["download", "erallm-dev/demo", "--revision=v2"]
    );

    // Defensively reject flag-like HfRef even if constructed bypassing parse_hf_ref.
    let bad_rev = HfRef {
        org: "erallm-dev",
        name: "demo",
        repo: "erallm-dev/demo",
        rev: Some("--local-dir"),
    };
    assert!(download_via_hf_cli(&stub, &bad_rev).is_err());
    let bad_repo = HfRef {
        org: "--local-dir",
        name: "demo",
        repo: "--local-dir/demo",
        rev: None,
    };
    assert!(download_via_hf_cli(&stub, &bad_repo).is_err());

    // Missing manifest.json in downloaded dir must fail closed.
    fs::remove_file(snap_dir.join("manifest.json")).unwrap();
    let err = resolve_model_ref_with(
        "erallm-dev/demo:v2",
        |_| false,
        false,
        env_from(&env),
        download_via_hf_cli,
    )
    .unwrap_err();
    assert!(err.to_string().contains("missing manifest.json"), "{err}");

    fixtures::cleanup(&root);
}

#[cfg(unix)]
#[test]
fn materialize_hf_snapshot_handles_nested_subdirs_and_rejects_symlink_dirs() {
    use std::os::unix::fs::symlink;

    let root = fixtures::scratch_dir("hf_resolve_nested_subdirs");
    let hub = root.join("hub");
    let repo_dir = hub.join("models--erallm-dev--nested-model");
    let blobs = repo_dir.join("blobs");
    let snap = repo_dir.join("snapshots").join("cafebabe1234");
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(snap.join("shards").join("deep")).unwrap();

    // Case 1: regular manifest.json + nested symlink shard (must detect nested symlink and
    // materialize both top-level regular files and nested symlinks/regular files).
    fs::write(
        snap.join("manifest.json"),
        b"{\"format\":\"erallm-checkpoint\"}",
    )
    .unwrap();
    let blob_shard = blobs.join("shard_blob_sha");
    fs::write(&blob_shard, b"nested-shard-bytes").unwrap();
    symlink(
        "../../../../blobs/shard_blob_sha",
        snap.join("shards")
            .join("deep")
            .join("model-00001.safetensors"),
    )
    .unwrap();
    fs::write(snap.join("shards").join("notes.txt"), b"regular-nested").unwrap();

    let mat = materialize_hf_snapshot(&snap).unwrap();
    assert_ne!(mat, snap);
    let mat_shard = mat
        .join("shards")
        .join("deep")
        .join("model-00001.safetensors");
    assert!(fs::symlink_metadata(&mat_shard)
        .unwrap()
        .file_type()
        .is_file());
    assert_eq!(fs::read(&mat_shard).unwrap(), b"nested-shard-bytes");
    assert_eq!(
        fs::read(mat.join("shards").join("notes.txt")).unwrap(),
        b"regular-nested"
    );

    // Case 2: symlinked directory pointing inside blobs/ must be rejected (not a regular file).
    let blob_dir = blobs.join("subdir_inside_blobs");
    fs::create_dir_all(&blob_dir).unwrap();
    symlink(
        "../../../blobs/subdir_inside_blobs",
        snap.join("shards").join("bad_dir"),
    )
    .unwrap();
    let err = materialize_hf_snapshot(&snap).unwrap_err();
    assert!(
        err.to_string().contains("does not point to a regular file"),
        "{err}"
    );
    fs::remove_file(snap.join("shards").join("bad_dir")).unwrap();

    // Case 3: nested symlink escaping blobs/ must be rejected fail-closed.
    let outside = root.join("outside.bin");
    fs::write(&outside, b"secret").unwrap();
    symlink(&outside, snap.join("shards").join("escape.bin")).unwrap();
    let err = materialize_hf_snapshot(&snap).unwrap_err();
    assert!(
        err.to_string().contains("outside repository blobs/"),
        "{err}"
    );
    fs::remove_file(snap.join("shards").join("escape.bin")).unwrap();

    // Case 4: nesting deeper than MAX_SNAPSHOT_DEPTH must fail closed.
    let mut too_deep = snap.join("shards");
    for i in 0..17 {
        too_deep = too_deep.join(format!("d{i}"));
    }
    fs::create_dir_all(&too_deep).unwrap();
    let err = materialize_hf_snapshot(&snap).unwrap_err();
    assert!(err.to_string().contains("maximum nesting depth"), "{err}");

    fixtures::cleanup(&root);
}

#[cfg(windows)]
#[test]
fn hf_cmd_delegation_verifies_manifest_and_returns_snapshot_on_windows() {
    let root = fixtures::scratch_dir("hf_resolve_win_cmd");
    let bin_dir = root.join("bin");
    let snap_dir = root.join("downloaded_snap");
    fs::create_dir_all(&bin_dir).unwrap();
    fs::create_dir_all(&snap_dir).unwrap();
    fs::write(snap_dir.join("manifest.json"), b"{}").unwrap();

    // Bare extensionless `hf` must be ignored on Windows in favor of `hf.cmd`.
    fs::write(bin_dir.join("hf"), "#!/bin/sh\necho bad\n").unwrap();
    let stub = bin_dir.join("hf.cmd");
    let script = format!("@echo off\r\necho {}\r\n", snap_dir.display());
    fs::write(&stub, script).unwrap();

    let env = [
        (
            "HF_HUB_CACHE",
            root.join("empty_hub").to_string_lossy().into_owned(),
        ),
        ("PATH", bin_dir.to_string_lossy().into_owned()),
    ];
    let resolved = resolve_model_ref_with(
        "erallm-dev/demo:v2",
        |_| false,
        false,
        env_from(&env),
        download_via_hf_cli,
    )
    .unwrap();
    assert_eq!(resolved, snap_dir);

    fixtures::cleanup(&root);
}
