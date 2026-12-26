//! The build plan must be testable without nvcc or a GPU.
#[path = "../build_support.rs"]
mod build_support;

use std::path::Path;

#[test]
fn architecture_and_overrides() {
    assert!(!build_support::mma("sm_75", None));
    for arch in [
        "sm_80", "sm_86", "sm_89", "sm_90", "sm_90a", "sm_100", "native",
    ] {
        assert!(build_support::mma(arch, None));
        assert!(!build_support::mma(arch, Some("0")));
    }
    assert!(build_support::mma("sm_75", Some("1")));
}

#[test]
#[should_panic(expected = "must be 0 or 1")]
fn invalid_override_fails_closed() {
    build_support::mma("sm_89", Some("true"));
}

#[test]
fn toolkit_layout_follows_target() {
    let root = Path::new("cuda");
    for (arch, dir) in [("x86_64", "x86_64"), ("aarch64", "sbsa")] {
        assert_eq!(
            build_support::lib_dirs(root, arch, false),
            [
                root.join("lib64"),
                root.join(format!("targets/{dir}-linux/lib"))
            ]
        );
    }
    assert_eq!(
        build_support::lib_dirs(root, "x86_64", true),
        [root.join("lib/x64")]
    );
}

#[test]
fn discovers_sorted_translation_units_including_router() {
    let units = build_support::units(Path::new("csrc/src"));
    assert!(units.is_sorted());
    let mut order = build_support::compile_order(&units);
    assert!(units[order[0]].ends_with("trellis_smallm_mma_v2.cu"));
    order.sort_unstable();
    assert!(order.into_iter().eq(0..units.len()));
    assert!(units.iter().all(|p| p.extension().unwrap() == "cu"));
    for name in ["cuda_engine_probit.cu", "probit_router_kernels.cu"] {
        assert!(units.iter().any(|p| p.ends_with(name)));
    }
}
