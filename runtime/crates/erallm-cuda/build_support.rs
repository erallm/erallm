//! CUDA toolchain policy shared by the Cargo build script and CPU-only tests.
use std::fs;
use std::path::{Path, PathBuf};

pub fn units(src: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<_> = fs::read_dir(src)
        .expect("read CUDA sources")
        .map(|entry| entry.expect("read CUDA source entry").path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "cu") && p.is_file())
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no CUDA sources in {}", src.display());
    paths
}

/// Launch the template-heavy small-M kernels first. On T4 this unit was still compiling
/// after all 49 others had finished. Keep the archive and log order independent of scheduling.
pub fn compile_order(sources: &[PathBuf]) -> Vec<usize> {
    let mut order: Vec<_> = (0..sources.len()).collect();
    order.sort_by_key(|&i| !sources[i].ends_with("trellis_smallm_mma_v2.cu"));
    order
}

// Digitless targets rely on the device-pass guards and runtime capability probes.
pub fn mma(arch: &str, requested: Option<&str>) -> bool {
    match requested {
        Some("0") => false,
        Some("1") => true,
        Some("") | None => {
            let digits: String = arch.chars().filter(char::is_ascii_digit).collect();
            !matches!(digits.parse::<u32>(), Ok(sm) if sm < 80)
        }
        _ => panic!("ERALLM_GDN_CHUNK_WY_MMA_ENABLED must be 0 or 1"),
    }
}

pub fn lib_dirs(root: &Path, arch: &str, msvc: bool) -> Vec<PathBuf> {
    if msvc {
        return vec![root.join("lib/x64")];
    }
    let target = if arch == "aarch64" { "sbsa" } else { "x86_64" };
    vec![
        root.join("lib64"),
        root.join(format!("targets/{target}-linux/lib")),
    ]
}
