//! Build the native CUDA archive without requiring Bash or a running GPU.
mod build_support;

use std::env;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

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
    let roots: Vec<PathBuf> = ["CUDA_HOME", "CUDA_PATH"]
        .iter()
        .filter_map(|name| setting(name).map(PathBuf::from))
        .collect();
    let dir = if let Some(prebuilt) = setting("ERALLM_CUDA_LIB_DIR") {
        PathBuf::from(prebuilt)
    } else {
        let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("erallm_cuda_build");
        compile(&dir, &roots, msvc).expect("build CUDA archive");
        dir
    };
    println!("cargo:rustc-link-search=native={}", dir.display());
    for root in roots.iter().chain(default_roots(msvc).iter()) {
        for lib in build_support::lib_dirs(root, &arch, msvc) {
            if lib.is_dir() {
                println!("cargo:rustc-link-search=native={}", lib.display());
            }
        }
    }
    println!("cargo:rustc-link-lib=static=erallm_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        for lib in ["stdc++", "pthread", "dl", "m"] {
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
    }
}

fn default_roots(msvc: bool) -> Vec<PathBuf> {
    if msvc {
        vec![]
    } else {
        vec!["/usr/local/cuda".into(), "/opt/cuda".into()]
    }
}

fn compiler(roots: &[PathBuf], msvc: bool) -> PathBuf {
    if let Some(path) = setting("NVCC") {
        return path.into();
    }
    let name = if msvc { "nvcc.exe" } else { "nvcc" };
    roots
        .iter()
        .map(|p| p.join("bin"))
        .chain(env::split_paths(&env::var_os("PATH").unwrap_or_default()))
        .chain(default_roots(msvc).iter().map(|p| p.join("bin")))
        .map(|dir| dir.join(name))
        .find(|path| path.is_file())
        .expect("nvcc not found, set CUDA_HOME, CUDA_PATH or NVCC")
}

fn compile(dir: &Path, roots: &[PathBuf], msvc: bool) -> io::Result<()> {
    let nvcc = compiler(roots, msvc);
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
    let flags = [
        format!("-arch={arch}"),
        format!("-DERALLM_GDN_CHUNK_WY_MMA_ENABLED={}", u8::from(mma)),
    ];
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
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| {
                while let Some(&i) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let src = &sources[i];
                    let log = objects[i].with_extension("ptxas.log");
                    let file = File::create(&log).expect("create compiler log");
                    let status = Command::new(&nvcc)
                        .arg("-ccbin")
                        .arg(&host)
                        .args(&flags)
                        .args([
                            "-std=c++17",
                            "-O3",
                            "--objdir-as-tempdir",
                            "-Xcompiler",
                            if msvc {
                                "/EHsc /fp:precise"
                            } else {
                                "-fPIC -Wall -Wextra -fno-fast-math"
                            },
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

fn archive(dir: &Path, objects: &[PathBuf], msvc: bool) -> io::Result<()> {
    let archive = dir.join(if msvc {
        "erallm_cuda.lib"
    } else {
        "liberallm_cuda.a"
    });
    if archive.exists() {
        fs::remove_file(&archive)?;
    }
    let mut ar =
        Command::new(setting("AR").unwrap_or_else(|| if msvc { "lib.exe" } else { "ar" }.into()));
    if msvc {
        ar.arg("/NOLOGO").arg(format!("/OUT:{}", archive.display()));
    } else {
        ar.arg("rcs").arg(archive);
    }
    assert!(ar.args(objects).status()?.success(), "CUDA archive failed");
    Ok(())
}
