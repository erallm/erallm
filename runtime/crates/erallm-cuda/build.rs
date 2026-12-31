//! Build the native CUDA archive without requiring Bash or a running GPU.
mod build_support;

use std::env;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

fn setting(name: &str) -> Option<OsString> {
    env::var_os(name).filter(|s| !s.is_empty())
}

fn main() {
    for path in ["csrc/include", "csrc/src", "build_support.rs"] {
        println!("cargo:rerun-if-changed={path}");
    }
    for name in [
        "ERALLM_CUDA_LIB_DIR",
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_ARCH",
        "ERALLM_GDN_CHUNK_WY_MMA_ENABLED",
        "CUDAHOSTCXX",
        "CXX",
        "NVCC",
        "NVCC_JOBS",
        "AR",
        "PTXAS_LOG",
        "RUSTC_WORKSPACE_WRAPPER",
        "PATH",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    if env::var_os("CARGO_FEATURE_CUDA").is_none()
        || env::var("RUSTC_WORKSPACE_WRAPPER")
            .unwrap_or_default()
            .contains("clippy-driver")
    {
        return;
    }
    let msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let mut roots: Vec<PathBuf> = ["CUDA_HOME", "CUDA_PATH"]
        .iter()
        .filter_map(|name| setting(name).map(PathBuf::from))
        .collect();
    let nvcc_opt = find_compiler(&roots, msvc);
    if let Some(nvcc_root) = nvcc_opt
        .as_deref()
        .and_then(Path::parent)
        .and_then(Path::parent)
    {
        let root_buf = nvcc_root.to_path_buf();
        if !roots.contains(&root_buf) {
            roots.push(root_buf);
        }
    }
    let search_roots: Vec<PathBuf> = roots
        .iter()
        .chain(default_roots(msvc).iter())
        .cloned()
        .collect();
    let prebuilt_dir = setting("ERALLM_CUDA_LIB_DIR").map(PathBuf::from);
    let cublas_dll = if msvc {
        Some(
            build_support::find_cublas_dll_with_prebuilt(
                prebuilt_dir.as_deref(),
                &search_roots,
                &arch,
                true,
            )
            .expect(
                "MSVC CUDA build requires cublas64_<major>.dll for /DELAYLOAD: neither \
                 bin/cublas64_*.dll nor a recognizable cublas64_<major>.dll import inside \
                 cublas.lib was found under ERALLM_CUDA_LIB_DIR or CUDA_HOME/CUDA_PATH/NVCC roots",
            ),
        )
    } else {
        None
    };
    let cublas_major = cublas_dll
        .as_deref()
        .and_then(build_support::cublas_dll_major);
    let dir = if let Some(prebuilt) = prebuilt_dir {
        prebuilt
    } else {
        let nvcc = nvcc_opt.expect("nvcc not found, set CUDA_HOME, CUDA_PATH or NVCC");
        let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("erallm_cuda_build");
        compile(&dir, &nvcc, msvc, cublas_major).expect("build CUDA archive");
        dir
    };
    println!("cargo:rustc-link-search=native={}", dir.display());
    let mut existing_lib_dirs = vec![dir];
    for root in &search_roots {
        for lib in build_support::lib_dirs(root, &arch, msvc) {
            if lib.is_dir() {
                println!("cargo:rustc-link-search=native={}", lib.display());
                existing_lib_dirs.push(lib);
            }
        }
    }
    println!("cargo:rustc-link-lib=static=erallm_cuda");
    let (cudart_kind, cudart_name) =
        build_support::cudart_link_lib(&existing_lib_dirs, msvc, crt_static());
    if msvc && cudart_kind == "dylib" {
        println!(
            "cargo:warning=linking cudart64_*.dll dynamically: build with \
             RUSTFLAGS=\"-C target-feature=+crt-static\" to embed the CUDA runtime"
        );
    }
    println!("cargo:rustc-link-lib={cudart_kind}={cudart_name}");
    println!("cargo:rustc-link-lib=dylib=cublas");
    if let Some(cublas_dll) = cublas_dll {
        println!("cargo:cublas_dll={cublas_dll}");
        println!("cargo:rustc-link-lib=dylib=delayimp");
        println!("cargo:rustc-link-arg-tests=/DELAYLOAD:{cublas_dll}");
    }
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        for lib in ["stdc++", "pthread", "dl", "m"] {
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
        if cudart_kind == "static" {
            println!("cargo:rustc-link-lib=dylib=rt");
        }
    }
}

fn crt_static() -> bool {
    env::var("CARGO_CFG_TARGET_FEATURE")
        .unwrap_or_default()
        .split(',')
        .any(|f| f == "crt-static")
}

fn default_roots(msvc: bool) -> Vec<PathBuf> {
    if msvc {
        vec![]
    } else {
        vec!["/usr/local/cuda".into(), "/opt/cuda".into()]
    }
}

fn find_compiler(roots: &[PathBuf], msvc: bool) -> Option<PathBuf> {
    if let Some(path) = setting("NVCC") {
        return Some(path.into());
    }
    let name = if msvc { "nvcc.exe" } else { "nvcc" };
    roots
        .iter()
        .map(|p| p.join("bin"))
        .chain(env::split_paths(&env::var_os("PATH").unwrap_or_default()))
        .chain(default_roots(msvc).iter().map(|p| p.join("bin")))
        .map(|dir| dir.join(name))
        .find(|path| path.is_file())
}

fn compile(dir: &Path, nvcc: &Path, msvc: bool, cublas_major: Option<u32>) -> io::Result<()> {
    let host = setting("CUDAHOSTCXX")
        .or_else(|| setting("CXX"))
        .unwrap_or_else(|| if msvc { "cl" } else { "g++" }.into());
    let arch = env::var("CUDA_ARCH")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "sm_89".into());
    let mma = build_support::mma(
        &arch,
        env::var("ERALLM_GDN_CHUNK_WY_MMA_ENABLED").ok().as_deref(),
    );
    let arch_flags = build_support::arch_flags(&arch);
    let mut flags = arch_flags.clone();
    flags.push(format!(
        "-DERALLM_GDN_CHUNK_WY_MMA_ENABLED={}",
        u8::from(mma)
    ));
    if msvc {
        flags.push("-D_CRT_SECURE_NO_WARNINGS".into());
        if let Some(major) = cublas_major {
            flags.push(format!("-DERALLM_CUBLAS_LINK_MAJOR={major}"));
        }
    }
    let crt_static = crt_static();
    let xcompiler = if msvc {
        format!(
            "-Xcompiler={}",
            build_support::msvc_host_compiler_flags(crt_static)
        )
    } else {
        "-Xcompiler=-fPIC,-Wall,-Wextra,-fno-fast-math".into()
    };
    let obj = dir.join("obj");
    fs::create_dir_all(&obj)?;
    let sources = build_support::units(Path::new("csrc/src"));
    let objects: Vec<_> = sources
        .iter()
        .map(|p| {
            obj.join(p.file_name().unwrap())
                .with_extension(if msvc { "obj" } else { "o" })
        })
        .collect();
    let jobs = setting("NVCC_JOBS")
        .or_else(|| setting("NUM_JOBS"))
        .map(|v| {
            v.to_string_lossy()
                .parse::<std::num::NonZeroUsize>()
                .expect("expected positive job count")
                .get()
        })
        .unwrap_or(1)
        .min(sources.len());
    let order = build_support::compile_order(&sources);
    let cpus = thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                while let Some(&i) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let src = &sources[i];
                    let log = objects[i].with_extension("ptxas.log");
                    let file = File::create(&log).expect("create compiler log");
                    let mut cmd = Command::new(nvcc);
                    if let Some(n) = build_support::nvcc_threads(src, &arch_flags, cpus) {
                        cmd.arg(format!("--threads={n}"));
                    }
                    let started = Instant::now();
                    let status = cmd
                        .arg("-ccbin")
                        .arg(&host)
                        .args(&flags)
                        .arg(&xcompiler)
                        .args([
                            "-std=c++17",
                            "-O3",
                            "--objdir-as-tempdir",
                            "-Xptxas=-v,-warn-spills",
                            "-DERALLM_HAS_CUDA=1",
                            "-Icsrc/include",
                            "-Icsrc/src",
                            "-c",
                        ])
                        .arg(src)
                        .arg("-o")
                        .arg(&objects[i])
                        .stdout(file.try_clone().unwrap())
                        .stderr(file)
                        .status()
                        .expect("invoke nvcc");
                    append_wall_time(&log, src, started.elapsed());
                    if !status.success() {
                        next.store(sources.len(), Ordering::Relaxed);
                        panic!(
                            "nvcc failed for {} ({status}): {}",
                            src.display(),
                            fs::read_to_string(log).unwrap_or_default()
                        );
                    }
                }
            });
        }
    });
    let mut log =
        File::create(setting("PTXAS_LOG").map_or_else(|| dir.join("ptxas.log"), PathBuf::from))?;
    for object in &objects {
        io::copy(
            &mut File::open(object.with_extension("ptxas.log"))?,
            &mut log,
        )?;
    }
    archive(dir, &objects, msvc)
}

/// Record the unit's wall time in its log so `PTXAS_LOG` shows the build's critical path.
fn append_wall_time(log: &Path, src: &Path, elapsed: Duration) {
    let line = format!(
        "[erallm-cuda build] {}: {:.1} s\n",
        src.display(),
        elapsed.as_secs_f64()
    );
    if let Ok(mut file) = fs::OpenOptions::new().append(true).open(log) {
        let _ = file.write_all(line.as_bytes());
    }
}

fn archive(dir: &Path, objects: &[PathBuf], msvc: bool) -> io::Result<()> {
    let archive_name = if msvc {
        "erallm_cuda.lib"
    } else {
        "liberallm_cuda.a"
    };
    let archive_path = dir.join(archive_name);
    if archive_path.exists() {
        fs::remove_file(&archive_path)?;
    }
    let rel_objects: Vec<PathBuf> = objects
        .iter()
        .map(|p| p.strip_prefix(dir).unwrap_or(p).to_path_buf())
        .collect();
    let mut ar =
        Command::new(setting("AR").unwrap_or_else(|| if msvc { "lib.exe" } else { "ar" }.into()));
    ar.current_dir(dir);
    if msvc {
        ar.arg("/NOLOGO").arg(format!("/OUT:{archive_name}"));
    } else {
        ar.arg("rcs").arg(archive_name);
    }
    assert!(
        ar.args(&rel_objects).status()?.success(),
        "CUDA archive failed"
    );
    Ok(())
}
