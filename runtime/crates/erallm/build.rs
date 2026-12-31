//! Embed the git revision for `erallm --version` (falls back to `unknown` outside a git checkout).

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (!s.is_empty()).then_some(s)
}

fn main() {
    let sha = git(&["rev-parse", "--short=12", "HEAD"]).unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=BUILD_GIT_SHA={sha}");
    for p in ["HEAD", "packed-refs"] {
        if let Some(path) = git(&["rev-parse", "--git-path", p]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    if let Some(r) = git(&["symbolic-ref", "-q", "HEAD"]) {
        if let Some(path) = git(&["rev-parse", "--git-path", &r]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        if let Ok(dll) = std::env::var("DEP_ERALLM_CUDA_CUBLAS_DLL") {
            let dll = dll.trim();
            if !dll.is_empty() {
                println!("cargo:rustc-link-lib=dylib=delayimp");
                println!("cargo:rustc-link-arg-bins=/DELAYLOAD:{dll}");
                println!("cargo:rustc-link-arg-tests=/DELAYLOAD:{dll}");
            }
        }
    }
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && std::env::var_os("CARGO_FEATURE_CUDA").is_some()
    {
        // Use DT_RPATH (`--disable-new-dtags`) so both direct `libcublas.so.12` and its
        // transitive `libcublasLt.so.12` resolve from the companion runtime extracted beside
        // `erallm` (or in `./lib`) without requiring `LD_LIBRARY_PATH`.
        println!("cargo:rustc-link-arg-bins=-Wl,--disable-new-dtags,-rpath,$ORIGIN:$ORIGIN/lib");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
