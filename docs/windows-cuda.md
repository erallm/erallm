# Windows x64 (`x86_64-pc-windows-msvc`) CUDA Support

This document describes native Windows x64 (`x86_64-pc-windows-msvc`) building, runtime DLL packaging, and verification status for EraLLM.

## Build Prerequisites

- Rust `1.98.1` (`x86_64-pc-windows-msvc`, pinned in `rust-toolchain.toml`)
- Visual Studio 2022 C++ x64 build tools (`cl.exe`, `lib.exe`, Windows SDK) initialized via the **x64 Native Tools Command Prompt for VS 2022** or `vcvarsall.bat x64`
- For `--features cuda`: NVIDIA CUDA Toolkit 12.8+ (`CUDA_PATH` set and `nvcc.exe` on `PATH`). CUDA 12.8 natively supports VS 2022 17.x toolsets and `sm_80` through `sm_120`.

## Building from Source (PowerShell)

0-GPU (`check` and `mock` backend only):

```powershell
cargo build --locked --release --bin erallm
.\target\release\erallm.exe check format\vectors\minimal_checkpoint --json
```

Native NVIDIA CUDA (default target `sm_89`; pass a single arch or comma-separated multi-arch fatbin via `CUDA_ARCH`):

```powershell
$env:CUDA_ARCH = "sm_89"
$env:NVCC_JOBS = "$env:NUMBER_OF_PROCESSORS"
cargo build --locked --release -p erallm --features cuda --bin erallm
```

Multi-architecture fatbin example covering Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100`/`sm_120`) plus `compute_120` forward-compatible PTX. The build gives the long-pole unit (`trellis_smallm_mma_v2.cu`) one `nvcc --threads` worker per target, capped at the CPU count; set `PTXAS_LOG` to a path to keep the per-unit compile times:

```powershell
$env:CUDA_ARCH = "sm_80,sm_86,sm_89,sm_90,sm_100,sm_120,compute_120"
$env:NVCC_JOBS = "$env:NUMBER_OF_PROCESSORS"
cargo build --locked --release -p erallm --features cuda --bin erallm
```

## Runtime Linking and DLL Distribution

- **Static C runtime:** `.cargo/config.toml` builds `x86_64-pc-windows-msvc` with `+crt-static`, and `build.rs` compiles the CUDA host code with `/MT` to match. NVIDIA's `cudart_static.lib` already pulls the static CRT, so the default `/MD` link mixed two C runtimes (linker warning LNK4098). The released `erallm.exe` needs no Visual C++ Redistributable. `cargo install` ignores the repository `.cargo/config.toml`; such a `/MD` build links `cudart64_12.dll` dynamically and prints a build warning. Set `RUSTFLAGS="-C target-feature=+crt-static"` to keep the CUDA runtime embedded.
- **Static CUDA runtime (`cudart_static.lib`):** On MSVC, `erallm-cuda/build.rs` links `cudart_static.lib` statically when present in `CUDA_PATH\lib\x64`, eliminating any startup dependency on `cudart64_12.dll`.
- **Delay-loaded cuBLAS (`cublas64_12.dll`):** `erallm` links `cublas.lib` with `/DELAYLOAD:cublas64_12.dll` (`delayimp.lib`) and probes `LoadLibraryExW` with restricted search paths (`LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`, then absolute `CUDA_PATH`/`CUDA_HOME` `bin` paths with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`, never CWD or arbitrary `PATH`) before `cublasCreate` (a failed delay load would raise an SEH exception instead of an error). As a result, `erallm.exe --version`, `erallm.exe check`, and `--backend mock` work on any Windows x64 machine without CUDA DLLs on `PATH`, while `--backend cuda` returns an error naming the missing DLL, the Win32 error code, the `cublasLt64_12.dll` dependency, and the runtime zip.
- **Companion runtime zip:** Release builds split the small CLI binary archive (`*-x86_64-pc-windows-msvc-cuda12.zip`) from the larger unmodified NVIDIA cuBLAS DLL archive (`*-x86_64-pc-windows-msvc-cuda12-runtime.zip`, containing `cublas64_12.dll`, `cublasLt64_12.dll`, and `NVIDIA_CUDA_EULA.txt`). Users without the CUDA 12 Toolkit installed extract both zips into the same directory; users with an existing CUDA 12 Toolkit installation need only the CLI archive. An up-to-date NVIDIA Display Driver (`nvcuda.dll`) is required on the host.

## Windows Runtime Behavior

- **Graceful shutdown:** `erallm` installs a process-wide Windows console control handler (`SetConsoleCtrlHandler` via `ctrlc` with `termination`) that flips the shutdown flag for graceful draining on `CTRL_C_EVENT` and `CTRL_BREAK_EVENT` (console close, logoff, and shutdown events are forwarded on a best-effort basis because Windows may terminate the process shortly after the control handler returns).
- **Large NTFS `ple_table.bin` mappings:** `Q4Ples1Table::open_lazy` opens `ple_table.bin` with `FILE_FLAG_RANDOM_ACCESS` (`0x1000_0000`) so decode-time row lookups do not trigger sequential read-ahead. The post-upload warm-up calls `PrefetchVirtualMemory` on the whole mapping before it touches each 4 KiB page, which is the Windows counterpart of the Linux `MADV_NORMAL` read-ahead pass. A rejected prefetch only costs speed. `MmapFile::advise_willneed` also maps to `PrefetchVirtualMemory` on Windows.
- **Hugging Face Hub cache:** `hf_resolve` honors `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `HF_HOME`, `XDG_CACHE_HOME`, `HOME`, and `USERPROFILE`, locates `.exe`/`.cmd`/`.bat` CLI wrappers on `PATH`, and uses zero-copy NTFS hardlinks (with copy fallback) if symlinked HF snapshots are present.

## Verification Status and Real-GPU Acceptance Checklist

### Verified in 0-GPU CI (`windows-2022`)

- `cargo clippy --locked --workspace --all-targets -- -D warnings` (Windows `nocuda`)
- `cargo test --locked --workspace --release --offline` (Windows `nocuda`, including signal, `FILE_FLAG_RANDOM_ACCESS` mmap, `PrefetchVirtualMemory`, `USERPROFILE`/`hf.cmd` resolution, and golden CLI snapshots)
- `dumpbin /dependents` on the `nocuda` and CUDA `erallm.exe`: no `VCRUNTIME140.dll`/`MSVCP140.dll`, and the CUDA link log has no LNK4098
- MSVC `cl.exe` compilation and execution of the 0-GPU C++ component test suite (`test_cpu_components.cpp`)
- Full `nvcc.exe` + `cl.exe` + `lib.exe` build of all 50 `.cu` translation units and release link of `erallm.exe --features cuda`
- PE import verification (`dumpbin /dependents`: zero `cudart64_*.dll`, zero VC++ Redistributable DLLs, delay-loaded `cublas64_12.dll`)
- Stripped-`PATH` 0-GPU execution of `erallm.exe --version`, `erallm.exe check`, and `erallm.exe bench --backend mock`
- `cargo test --locked --release -p erallm-cuda --features cuda --lib` linked against `erallm_cuda.lib`

### Not Yet Verified (Requires Real Windows NVIDIA SM80+ GPU Hardware)

- End-to-end CUDA token generation, speculative decoding, and logits parity against Linux RTX 4090 receipts on a physical Windows SM80+ GPU (`sm_86`/`sm_89`/`sm_120`)
- Companion `-cuda12-runtime.zip` extraction on a clean Windows machine with NVIDIA Display Driver only (no CUDA Toolkit installed)
- NTFS large-file `ple_table.bin` (7-14 GiB) warm-up, steady-state decode throughput, and `GetProcessMemoryInfo` peak working-set reporting under real memory pressure
- `PrefetchVirtualMemory` warm-up speed on local NVMe. On the `windows-2022` runner disk (about 0.24 GiB/s cold reads) the 1 GiB cold-file benchmark measured the same time with and without the prefetch (4.1-4.4 s per variant), so the disk, not the fault pattern, bounded that run. The same run showed no warm-up cost from `FILE_FLAG_RANDOM_ACCESS`. Rerun it on NVMe with `cargo test --release -p erallm-assets --lib mmap::tests::bench_cold_warm_windows -- --ignored --nocapture`

Minimal real-hardware Windows GPU acceptance commands:

```powershell
# 1. Verify checkpoint integrity and CUDA backend availability
.\erallm.exe --version
.\erallm.exe check <CHECKPOINT_DIR> --json

# 2. Greedy determinism smoke (compare tokens against Linux RTX 4090 reference)
.\erallm.exe run <CHECKPOINT_DIR> --backend cuda --temperature 0 --max-tokens 64 --prompt "Explain radix trees concisely."

# 3. Throughput and peak RSS check with 7-14 GiB NTFS ple_table.bin
.\erallm.exe bench <CHECKPOINT_DIR> --backend cuda --prompt-len 512 --gen-len 128 --reps 3 --json

# 4. Graceful Ctrl+C shutdown on HTTP server
.\erallm.exe serve <CHECKPOINT_DIR> --backend cuda --port 8080
```
