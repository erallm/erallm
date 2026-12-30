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
                root.join("lib"),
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

#[test]
fn arch_flags_supports_single_and_multi_arch_fatbins() {
    assert_eq!(build_support::arch_flags("sm_89"), ["-arch=sm_89"]);
    assert_eq!(build_support::arch_flags("native"), ["-arch=native"]);
    assert_eq!(
        build_support::arch_flags("sm_80,sm_86,sm_89,sm_90,sm_120,compute_120"),
        [
            "-gencode=arch=compute_80,code=sm_80",
            "-gencode=arch=compute_86,code=sm_86",
            "-gencode=arch=compute_89,code=sm_89",
            "-gencode=arch=compute_90,code=sm_90",
            "-gencode=arch=compute_120,code=sm_120",
            "-gencode=arch=compute_120,code=compute_120",
        ]
    );
    assert_eq!(
        build_support::arch_flags("sm_75; sm_90a"),
        [
            "-gencode=arch=compute_75,code=sm_75",
            "-gencode=arch=compute_90a,code=sm_90a",
        ]
    );
    assert!(build_support::mma("sm_75,sm_80,sm_89", None));
    assert!(!build_support::mma("sm_75,compute_75", None));
}

#[test]
fn only_the_long_pole_unit_gets_nvcc_threads() {
    let fat = build_support::arch_flags("sm_80,sm_86,sm_89,sm_90,sm_100,sm_120,compute_120");
    let pole = Path::new("csrc/src/trellis_smallm_mma_v2.cu");
    let other = Path::new("csrc/src/cuda_engine_decode.cu");
    assert_eq!(build_support::nvcc_threads(pole, &fat, 4), Some(4));
    assert_eq!(build_support::nvcc_threads(pole, &fat, 64), Some(7));
    assert_eq!(build_support::nvcc_threads(pole, &fat, 1), None);
    assert_eq!(build_support::nvcc_threads(other, &fat, 64), None);
    let single = build_support::arch_flags("sm_89");
    assert_eq!(build_support::nvcc_threads(pole, &single, 64), None);
}

#[test]
#[should_panic(expected = "unsupported multi-arch")]
fn invalid_multi_arch_token_fails_closed() {
    let _ = build_support::arch_flags("sm_89,native");
}

#[test]
fn msvc_crt_and_windows_runtime_discovery() {
    assert_eq!(
        build_support::msvc_host_compiler_flags(false),
        "/MD,/EHsc,/fp:precise,/utf-8,/bigobj"
    );
    assert_eq!(
        build_support::msvc_host_compiler_flags(true),
        "/MT,/EHsc,/fp:precise,/utf-8,/bigobj"
    );

    let root = erallm_runtime::fixtures::scratch_dir("cuda_build_support_win");
    let lib_x64 = root.join("lib").join("x64");
    let bin_dir = root.join("bin");
    std::fs::create_dir_all(&lib_x64).unwrap();
    std::fs::create_dir_all(&bin_dir).unwrap();

    assert_eq!(
        build_support::cudart_link_lib(std::slice::from_ref(&lib_x64), true, true),
        ("dylib", "cudart")
    );
    std::fs::write(lib_x64.join("cudart_static.lib"), b"").unwrap();
    assert_eq!(
        build_support::cudart_link_lib(std::slice::from_ref(&lib_x64), true, true),
        ("static", "cudart_static")
    );
    assert_eq!(
        build_support::cudart_link_lib(std::slice::from_ref(&lib_x64), false, true),
        ("dylib", "cudart")
    );
    // On Linux, prefer `libcudart_static.a` whenever present (independent of MSVC CRT mode).
    std::fs::write(lib_x64.join("libcudart_static.a"), b"").unwrap();
    assert_eq!(
        build_support::cudart_link_lib(std::slice::from_ref(&lib_x64), false, false),
        ("static", "cudart_static")
    );
    assert_eq!(
        build_support::cudart_link_lib(std::slice::from_ref(&lib_x64), false, true),
        ("static", "cudart_static")
    );
    // A `/MD` build must not pull the static CRT through cudart_static.lib (LNK4098).
    assert_eq!(
        build_support::cudart_link_lib(std::slice::from_ref(&lib_x64), true, false),
        ("dylib", "cudart")
    );

    std::fs::write(bin_dir.join("cublasLt64_12.dll"), b"").unwrap();
    assert_eq!(
        build_support::find_cublas_dll(std::slice::from_ref(&root), "x86_64", true),
        None
    );
    std::fs::write(bin_dir.join("cublas64_12.dll"), b"").unwrap();
    std::fs::write(lib_x64.join("cublas.lib"), b"").unwrap();
    assert_eq!(
        build_support::find_cublas_dll(std::slice::from_ref(&root), "x86_64", true).as_deref(),
        Some("cublas64_12.dll")
    );

    // Mixed CUDA 12 (first in linker order) + CUDA 13 (second) must match the linked cublas.lib.
    let root13 = erallm_runtime::fixtures::scratch_dir("cuda_build_support_win13");
    let lib13 = root13.join("lib").join("x64");
    let bin13 = root13.join("bin").join("x64");
    std::fs::create_dir_all(&lib13).unwrap();
    std::fs::create_dir_all(&bin13).unwrap();
    std::fs::write(lib13.join("cublas.lib"), b"").unwrap();
    std::fs::write(bin13.join("cublas64_13.dll"), b"").unwrap();
    let mixed_12_first = [root.clone(), root13.clone()];
    assert_eq!(
        build_support::find_cublas_dll(&mixed_12_first, "x86_64", true).as_deref(),
        Some("cublas64_12.dll")
    );
    let mixed_13_first = [root13.clone(), root.clone()];
    assert_eq!(
        build_support::find_cublas_dll(&mixed_13_first, "x86_64", true).as_deref(),
        Some("cublas64_13.dll")
    );
    assert_eq!(build_support::cublas_dll_major("cublas64_12.dll"), Some(12));
    assert_eq!(build_support::cublas_dll_major("CUBLAS64_13.DLL"), Some(13));
    assert_eq!(build_support::cublas_dll_major("cublasLt64_12.dll"), None);

    erallm_runtime::fixtures::cleanup(&root13);
    erallm_runtime::fixtures::cleanup(&root);
}

#[test]
fn cublas_import_lib_and_prebuilt_precedence() {
    let root13 = erallm_runtime::fixtures::scratch_dir("cuda_build_support_prec_r13");
    let lib13 = root13.join("lib").join("x64");
    let bin13 = root13.join("bin").join("x64");
    std::fs::create_dir_all(&lib13).unwrap();
    std::fs::create_dir_all(&bin13).unwrap();
    std::fs::write(lib13.join("cublas.lib"), b"").unwrap();
    std::fs::write(bin13.join("cublas64_13.dll"), b"").unwrap();

    // Import-library fallback when `cublas.lib` is present without `bin/cublas64_*.dll`,
    // and fail-closed behavior (no cross-root fallback) when the linked `cublas.lib` has no
    // recognizable or unambiguous DLL name.
    let lib_only = erallm_runtime::fixtures::scratch_dir("cuda_build_support_lib_only");
    let lib_only_x64 = lib_only.join("lib").join("x64");
    std::fs::create_dir_all(&lib_only_x64).unwrap();
    std::fs::write(lib_only_x64.join("cublas.lib"), b"").unwrap();
    assert_eq!(
        build_support::find_cublas_dll(&[lib_only.clone(), root13.clone()], "x86_64", true),
        None
    );
    std::fs::write(
        lib_only_x64.join("cublas.lib"),
        b"!<arch>\n\0cublasCreate_v2\0CUBLAS64_12.DLL\0",
    )
    .unwrap();
    assert_eq!(
        build_support::find_cublas_dll(&[lib_only.clone(), root13.clone()], "x86_64", true)
            .as_deref(),
        Some("cublas64_12.dll")
    );
    std::fs::write(
        lib_only_x64.join("cublas.lib"),
        b"!<arch>\n\0cublas64_12.dll\0cublas64_13.dll\0",
    )
    .unwrap();
    assert_eq!(
        build_support::find_cublas_dll(std::slice::from_ref(&lib_only), "x86_64", true),
        None
    );

    // Same-root mismatch regression: when both CUDA 12 and CUDA 13 DLLs sit in one root,
    // the linked `cublas.lib` import library is authoritative (prevents LNK4199).
    let mixed_same = erallm_runtime::fixtures::scratch_dir("cuda_build_support_mixed_same");
    let mixed_lib = mixed_same.join("lib").join("x64");
    let mixed_bin = mixed_same.join("bin");
    std::fs::create_dir_all(&mixed_lib).unwrap();
    std::fs::create_dir_all(&mixed_bin).unwrap();
    std::fs::write(mixed_bin.join("cublas64_12.dll"), b"").unwrap();
    std::fs::write(mixed_bin.join("cublas64_13.dll"), b"").unwrap();
    std::fs::write(
        mixed_lib.join("cublas.lib"),
        b"!<arch>\n\0cublasCreate_v2\0cublas64_12.dll\0",
    )
    .unwrap();
    assert_eq!(
        build_support::find_cublas_dll(std::slice::from_ref(&mixed_same), "x86_64", true)
            .as_deref(),
        Some("cublas64_12.dll")
    );
    // Without a recognizable import in `cublas.lib`, ambiguous DLL majors in `bin/` fail closed.
    std::fs::write(mixed_lib.join("cublas.lib"), b"").unwrap();
    assert_eq!(
        build_support::find_cublas_dll(std::slice::from_ref(&mixed_same), "x86_64", true),
        None
    );

    // Prebuilt `ERALLM_CUDA_LIB_DIR` precedes Toolkit roots in linker search order: a CUDA 12
    // `cublas.lib` there must beat a CUDA 13 Toolkit root (and fail closed if unrecognizable).
    let prebuilt = erallm_runtime::fixtures::scratch_dir("cuda_build_support_prebuilt");
    std::fs::create_dir_all(&prebuilt).unwrap();
    assert_eq!(
        build_support::find_cublas_dll_with_prebuilt(
            Some(&prebuilt),
            std::slice::from_ref(&root13),
            "x86_64",
            true
        )
        .as_deref(),
        Some("cublas64_13.dll")
    );
    std::fs::write(
        prebuilt.join("cublas.lib"),
        b"!<arch>\n\0cublasCreate_v2\0cublas64_12.dll\0",
    )
    .unwrap();
    assert_eq!(
        build_support::find_cublas_dll_with_prebuilt(
            Some(&prebuilt),
            std::slice::from_ref(&root13),
            "x86_64",
            true
        )
        .as_deref(),
        Some("cublas64_12.dll")
    );
    std::fs::write(prebuilt.join("cublas.lib"), b"").unwrap();
    std::fs::write(prebuilt.join("cublas64_13.dll"), b"").unwrap();
    assert_eq!(
        build_support::find_cublas_dll_with_prebuilt(
            Some(&prebuilt),
            std::slice::from_ref(&root13),
            "x86_64",
            true
        ),
        None
    );
    std::fs::write(
        prebuilt.join("cublas.lib"),
        b"!<arch>\n\0cublasCreate_v2\0unknown_blas.dll\0",
    )
    .unwrap();
    assert_eq!(
        build_support::find_cublas_dll_with_prebuilt(
            Some(&prebuilt),
            std::slice::from_ref(&root13),
            "x86_64",
            true
        ),
        None
    );

    erallm_runtime::fixtures::cleanup(&prebuilt);
    erallm_runtime::fixtures::cleanup(&mixed_same);
    erallm_runtime::fixtures::cleanup(&lib_only);
    erallm_runtime::fixtures::cleanup(&root13);
}
