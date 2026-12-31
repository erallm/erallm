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

/// Template-heavy small-M kernels: the critical path of every CUDA build.
const LONG_POLE_UNIT: &str = "trellis_smallm_mma_v2.cu";

/// Launch the template-heavy small-M kernels first. On T4 this unit was still compiling
/// after all 49 others had finished. Keep the archive and log order independent of scheduling.
pub fn compile_order(sources: &[PathBuf]) -> Vec<usize> {
    let mut order: Vec<_> = (0..sources.len()).collect();
    order.sort_by_key(|&i| !sources[i].ends_with(LONG_POLE_UNIT));
    order
}

/// `nvcc --threads` for one unit of a multi-target fatbin build.
///
/// nvcc compiles the `-gencode` targets of one unit serially by default, so the long-pole unit
/// alone bounds a multi-target build. Only that unit gets one thread per target, capped by
/// `cpus`; the other units already run in parallel across jobs.
pub fn nvcc_threads(unit: &Path, arch_flags: &[String], cpus: usize) -> Option<usize> {
    let targets = arch_flags
        .iter()
        .filter(|f| f.starts_with("-gencode="))
        .count();
    let threads = targets.min(cpus);
    (unit.ends_with(LONG_POLE_UNIT) && threads > 1).then_some(threads)
}

fn valid_arch_suffix(suffix: &str) -> bool {
    let n_digits = suffix.chars().take_while(char::is_ascii_digit).count();
    let tail = &suffix[n_digits..];
    n_digits >= 2 && (tail.is_empty() || matches!(tail, "a" | "f"))
}

/// Convert `CUDA_ARCH` into `nvcc` architecture flags.
///
/// A single target (e.g. `sm_89`, `sm_75`, `native`) emits `-arch=<target>` verbatim.
/// A comma- or semicolon-separated list (e.g. `sm_80,sm_86,sm_89,sm_90,sm_120,compute_120`)
/// emits explicit `-gencode=arch=compute_XX,code=...` fatbin flags.
pub fn arch_flags(arch: &str) -> Vec<String> {
    let trimmed = arch.trim();
    assert!(!trimmed.is_empty(), "CUDA_ARCH must not be empty");
    if !trimmed.contains([',', ';']) {
        return vec![format!("-arch={trimmed}")];
    }
    let mut flags = Vec::new();
    for raw in trimmed.split([',', ';']) {
        let tok = raw.trim();
        assert!(
            !tok.is_empty(),
            "CUDA_ARCH `{arch}` contains an empty entry"
        );
        if let Some(suffix) = tok.strip_prefix("sm_") {
            assert!(
                valid_arch_suffix(suffix),
                "invalid CUDA_ARCH target `{tok}` (expected `sm_XX[a|f]`)"
            );
            flags.push(format!("-gencode=arch=compute_{suffix},code={tok}"));
        } else if let Some(suffix) = tok.strip_prefix("compute_") {
            assert!(
                valid_arch_suffix(suffix),
                "invalid CUDA_ARCH target `{tok}` (expected `compute_XX[a|f]`)"
            );
            flags.push(format!("-gencode=arch={tok},code={tok}"));
        } else {
            panic!(
                "unsupported multi-arch CUDA_ARCH entry `{tok}` (expected `sm_XX` or `compute_XX`)"
            );
        }
    }
    assert!(!flags.is_empty(), "CUDA_ARCH must list at least one target");
    flags
}

// Digitless targets rely on the device-pass guards and runtime capability probes.
// For multi-arch fatbins, enable SM80+ MMA if any listed target is digitless or >= sm_80.
pub fn mma(arch: &str, requested: Option<&str>) -> bool {
    match requested {
        Some("0") => false,
        Some("1") => true,
        Some("") | None => arch
            .split([',', ';'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .any(|tok| {
                let digits: String = tok.chars().filter(char::is_ascii_digit).collect();
                !matches!(digits.parse::<u32>(), Ok(sm) if sm < 80)
            }),
        _ => panic!("ERALLM_GDN_CHUNK_WY_MMA_ENABLED must be 0 or 1"),
    }
}

/// Host C++ flags passed to `cl.exe` via `nvcc -Xcompiler=...` matching Rust's selected CRT.
pub fn msvc_host_compiler_flags(crt_static: bool) -> &'static str {
    if crt_static {
        "/MT,/EHsc,/fp:precise,/utf-8,/bigobj"
    } else {
        "/MD,/EHsc,/fp:precise,/utf-8,/bigobj"
    }
}

pub fn lib_dirs(root: &Path, arch: &str, msvc: bool) -> Vec<PathBuf> {
    if msvc {
        return vec![root.join("lib/x64")];
    }
    let target = if arch == "aarch64" { "sbsa" } else { "x86_64" };
    vec![
        root.join("lib64"),
        root.join("lib"),
        root.join(format!("targets/{target}-linux/lib")),
    ]
}

/// Prefer static `cudart_static` on both MSVC (with `+crt-static`) and Linux so release binaries
/// need no `cudart64_*.dll` / `libcudart.so.*` at startup.
///
/// On MSVC, `cudart_static.lib` pulls the static CRT (`LIBCMT`), so it is only safe with
/// `+crt-static`; a `/MD` build (e.g. `cargo install`, which ignores workspace `.cargo/config.toml`)
/// links `cudart` dynamically instead of mixing two C runtimes. On Linux, `libcudart_static.a`
/// links cleanly against glibc without CRT conflicts and is preferred whenever present.
pub fn cudart_link_lib(
    search_lib_dirs: &[PathBuf],
    msvc: bool,
    crt_static: bool,
) -> (&'static str, &'static str) {
    if msvc {
        if crt_static
            && search_lib_dirs
                .iter()
                .any(|dir| dir.join("cudart_static.lib").is_file())
        {
            return ("static", "cudart_static");
        }
        return ("dylib", "cudart");
    }
    if search_lib_dirs
        .iter()
        .any(|dir| dir.join("libcudart_static.a").is_file())
    {
        ("static", "cudart_static")
    } else {
        ("dylib", "cudart")
    }
}

fn find_cublas_dll_in_dirs<'a>(dirs: impl IntoIterator<Item = &'a Path>) -> Option<String> {
    let mut found: Option<(u32, String)> = None;
    for dir in dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if !entry.path().is_file() {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let Some(major) = cublas_dll_major(&name) else {
                continue;
            };
            let canonical = format!("cublas64_{major}.dll");
            match &found {
                Some((prev_major, _)) if *prev_major != major => return None,
                Some(_) => {}
                None => found = Some((major, canonical)),
            }
        }
    }
    found.map(|(_, name)| name)
}

fn find_cublas_dll_in_root(root: &Path) -> Option<String> {
    let bin = root.join("bin");
    let bin_x64 = root.join("bin/x64");
    find_cublas_dll_in_dirs([bin.as_path(), bin_x64.as_path()])
}

/// Extract the major version from a `cublas64_<major>.dll` filename.
pub fn cublas_dll_major(dll_name: &str) -> Option<u32> {
    let lower = dll_name.to_ascii_lowercase();
    let digits = lower
        .strip_prefix("cublas64_")
        .and_then(|s| s.strip_suffix(".dll"))?;
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u32>().ok()
}

enum ImportLibProbe {
    Found(String),
    NotFound,
    Ambiguous,
}

/// Extract a unique `cublas64_<major>.dll` import name from a COFF `cublas.lib` archive.
fn cublas_dll_from_import_lib(lib_path: &Path) -> ImportLibProbe {
    let Ok(bytes) = fs::read(lib_path) else {
        return ImportLibProbe::NotFound;
    };
    let mut found: Option<(u32, String)> = None;
    for chunk in bytes.split(|&b| b == 0) {
        if chunk.len() < "cublas64_0.dll".len() || chunk.len() > 32 {
            continue;
        }
        let Ok(token) = std::str::from_utf8(chunk) else {
            continue;
        };
        let Some(major) = cublas_dll_major(token) else {
            continue;
        };
        let canonical = format!("cublas64_{major}.dll");
        match &found {
            Some((prev_major, _)) if *prev_major != major => return ImportLibProbe::Ambiguous,
            Some(_) => {}
            None => found = Some((major, canonical)),
        }
    }
    match found {
        Some((_, name)) => ImportLibProbe::Found(name),
        None => ImportLibProbe::NotFound,
    }
}

/// Discover the runtime `cublas64_<major>.dll` matching the first directory in linker search order
/// that supplies `cublas.lib` (`prebuilt_lib_dir`, then each Toolkit root's `lib_dirs`).
///
/// On MSVC, the linked `cublas.lib` import library is authoritative so a stray DLL from another
/// CUDA major version cannot produce a mismatched `/DELAYLOAD` (LNK4199). A prebuilt `cublas.lib`
/// in `prebuilt_lib_dir` must yield a unique recognizable import (never falling back to
/// neighboring DLLs); for a Toolkit root whose `cublas.lib` has no recognizable import entry, fall
/// back only to a unique `cublas64_<major>.dll` in that same root's `bin/` directories, never to a
/// later Toolkit root.
pub fn find_cublas_dll_with_prebuilt(
    prebuilt_lib_dir: Option<&Path>,
    roots: &[PathBuf],
    arch: &str,
    msvc: bool,
) -> Option<String> {
    if msvc {
        if let Some(dir) = prebuilt_lib_dir {
            let lib_path = dir.join("cublas.lib");
            if lib_path.is_file() {
                return match cublas_dll_from_import_lib(&lib_path) {
                    ImportLibProbe::Found(dll) => Some(dll),
                    ImportLibProbe::Ambiguous | ImportLibProbe::NotFound => None,
                };
            }
        }
        for root in roots {
            if let Some(lib_path) = lib_dirs(root, arch, true)
                .into_iter()
                .map(|dir| dir.join("cublas.lib"))
                .find(|path| path.is_file())
            {
                return match cublas_dll_from_import_lib(&lib_path) {
                    ImportLibProbe::Found(dll) => Some(dll),
                    ImportLibProbe::Ambiguous => None,
                    ImportLibProbe::NotFound => find_cublas_dll_in_root(root),
                };
            }
        }
    }
    roots.iter().find_map(|root| find_cublas_dll_in_root(root))
}

/// Discover the runtime `cublas64_<major>.dll` across Toolkit roots without a prebuilt lib dir.
#[allow(dead_code)]
pub fn find_cublas_dll(roots: &[PathBuf], arch: &str, msvc: bool) -> Option<String> {
    find_cublas_dll_with_prebuilt(None, roots, arch, msvc)
}
