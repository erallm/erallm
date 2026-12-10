//! Build script for `erallm-cuda`: compiles `csrc/` into `liberallm_cuda.a` when `--features cuda`.

use std::env;
use std::path::PathBuf;
use std::process::Command;

/// Chunk-64 WY GDN prefill uses `mma.sync.m16n8k16` (sm_80+). Explicit pre-sm_80 targets compile the
/// kernels out; digitless targets (e.g. `native`) keep compilation enabled and rely on the `__CUDA_ARCH__`
/// stub plus runtime `cc_major >= 8` gating in `launch_gdn_prefill_dispatch`.
fn gdn_chunk_wy_mma_enabled(arch: &str) -> bool {
    let digits: String = arch.chars().filter(char::is_ascii_digit).collect();
    !matches!(digits.parse::<u32>(), Ok(sm) if sm < 80)
}

fn main() {
    // Directory paths: cargo rescans every file below them (all `.cu` / `.cuh` / `.h` units, incl. new ones).
    println!("cargo:rerun-if-changed=csrc/include");
    println!("cargo:rerun-if-changed=csrc/src");
    println!("cargo:rerun-if-changed=csrc/build_static.sh");
    println!("cargo:rerun-if-env-changed=ERALLM_CUDA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=ERALLM_GDN_CHUNK_WY_MMA_ENABLED");
    println!("cargo:rerun-if-env-changed=CUDAHOSTCXX");
    println!("cargo:rerun-if-env-changed=CXX");
    println!("cargo:rerun-if-env-changed=RUSTC_WORKSPACE_WRAPPER");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    // `cargo clippy` type-checks without linking: skip the nvcc static library so the 0-GPU
    // `--features cuda` lint gate runs on hosts without a CUDA toolkit. Real builds stay strict.
    let wrapper = env::var("RUSTC_WORKSPACE_WRAPPER").unwrap_or_default();
    if wrapper.contains("clippy-driver") {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let csrc_dir = manifest_dir.join("csrc");

    if let Ok(prebuilt_dir) = env::var("ERALLM_CUDA_LIB_DIR") {
        println!("cargo:rustc-link-search=native={prebuilt_dir}");
    } else if csrc_dir.join("build_static.sh").is_file() {
        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR set by cargo"));
        let build_dir = out_dir.join("erallm_cuda_build");
        let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_owned());
        let mma = env::var("ERALLM_GDN_CHUNK_WY_MMA_ENABLED")
            .unwrap_or_else(|_| u8::from(gdn_chunk_wy_mma_enabled(&arch)).to_string());
        let status = Command::new("bash")
            .arg(csrc_dir.join("build_static.sh"))
            .env("OUT_DIR", &build_dir)
            .env("ERALLM_GDN_CHUNK_WY_MMA_ENABLED", mma)
            .status()
            .expect("invoke csrc/build_static.sh for erallm-cuda");
        assert!(
            status.success(),
            "csrc/build_static.sh failed for erallm-cuda"
        );
        println!("cargo:rustc-link-search=native={}", build_dir.display());
    } else {
        panic!(
            "erallm-cuda built with `--features cuda` but neither ERALLM_CUDA_LIB_DIR nor csrc/build_static.sh is present"
        );
    }

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_subdir = if target_arch == "aarch64" {
        "targets/sbsa-linux/lib"
    } else {
        "targets/x86_64-linux/lib"
    };

    if let Ok(cuda_home) = env::var("CUDA_HOME").or_else(|_| env::var("CUDA_PATH")) {
        println!("cargo:rustc-link-search=native={cuda_home}/lib64");
        let target_lib = PathBuf::from(&cuda_home).join(target_subdir);
        if target_lib.is_dir() {
            println!("cargo:rustc-link-search=native={}", target_lib.display());
        }
    } else {
        let opt_target = format!("/opt/cuda/{target_subdir}");
        let local_target = format!("/usr/local/cuda/{target_subdir}");
        for dir in [
            "/usr/local/cuda/lib64",
            local_target.as_str(),
            "/opt/cuda/lib64",
            opt_target.as_str(),
        ] {
            if PathBuf::from(dir).is_dir() {
                println!("cargo:rustc-link-search=native={dir}");
            }
        }
    }

    println!("cargo:rustc-link-lib=static=erallm_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=pthread");
        println!("cargo:rustc-link-lib=dylib=dl");
        println!("cargo:rustc-link-lib=dylib=m");
    }
}
