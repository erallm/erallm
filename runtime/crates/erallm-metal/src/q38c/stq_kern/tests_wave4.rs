//! 0-GPU tests for the ADR-0003 Wave 4 K6 `M = 4..=6` library (`wave4_k6_m6.metal`): structure, TG memory bounds,
//! baseline `stq.metal` isolation, and offline `xcrun metal -Werror` compilation of both Wave 4 libraries.

use super::*;

fn body<'s>(src: &'s str, name: &str) -> &'s str {
    let start = src
        .find(&format!("kernel void {name}("))
        .unwrap_or_else(|| panic!("{name} missing"));
    &src[start..start + src[start..].find("\n}\n").unwrap()]
}

#[test]
fn wave4_k6_cfgs_share_the_baseline_k_split_and_tps2() {
    let nks = |c: &(usize, usize, usize)| c.1 * c.2 / 8;
    let base_gemv = nks(&K6_GEMV_CFGS[0]);
    let base_sk = nks(&K6_SK_CFGS[0]);
    for (i, c) in WAVE4_K6_GEMV_CFGS.iter().enumerate() {
        assert_eq!(c.0, 4 + i);
        assert_eq!((c.1, c.2, nks(c)), (16, 2, base_gemv), "gemv m{}", c.0);
        assert_eq!(k6_gemv_threads(c.0), 512);
    }
    for (i, c) in WAVE4_K6_SK_CFGS.iter().enumerate() {
        assert_eq!(c.0, 4 + i);
        assert_eq!((c.1, c.2, nks(c)), (8, 2, base_sk), "sk m{}", c.0);
        assert_eq!(k6_sk_threads(c.0), 256);
    }
    assert_eq!((base_gemv, base_sk), (4, 2));
}

#[test]
fn wave4_k6_library_structure_and_tg_memory_bounds() {
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        let src = wave4_k6_library_src(&cfg);
        assert!(
            src.starts_with(&stq_msl_for(&cfg)),
            "baseline STQ source must prefix the Wave 4 library"
        );
        for &(m, nsg, tps) in &WAVE4_K6_GEMV_CFGS {
            let name = k6_gemv_name(m);
            let b = body(&src, &name);
            assert!(!b.contains("simdgroup_matrix") && b.contains("stq_unscaled_n<96u>"));
            assert!(b.contains("stq_h128_simd(xv * sv"));
            assert_eq!(
                b.matches("threadgroup_barrier(mem_flags").count(),
                2 * m + 1,
                "{name} barriers"
            );
            let smem_f32 = (m * 512).max((nsg * tps / 8) * 128);
            assert!(b.contains(&format!("threadgroup float smem[{smem_f32}];")));
            assert!(
                smem_f32 * 4 <= 16 * 1024,
                "{name}: {} B TG memory",
                smem_f32 * 4
            );
            assert!(b.contains(&format!("const uint m_live = min(dims.z, {m}u);")));
            assert_eq!(b, body(&k6_gemv_msl(&name, m, nsg, tps), &name));
        }
        for &(m, nsg, tps) in &WAVE4_K6_SK_CFGS {
            let name = k6_sk_name(m);
            let b = body(&src, &name);
            assert!(!b.contains("simdgroup_matrix") && b.contains("stq_unscaled_n<96u>"));
            assert_eq!(
                b.matches("threadgroup_barrier(mem_flags").count(),
                2 * m + 1
            );
            let smem_f32 = (m * 512).max((nsg * tps / 8) * 128);
            assert!(b.contains(&format!("threadgroup float smem[{smem_f32}];")));
            assert!(smem_f32 * 4 <= 16 * 1024);
            // Partials use the same `(s_id * m_live + t) * N` layout k_stq_k6_red_h128 reads for any m_live.
            assert!(b.contains("const uint pb = (s_id * m_live + "));
        }
    }
}

#[test]
fn wave4_k6_kernels_stay_out_of_the_baseline_stq_library() {
    let names = wave4_k6_kernel_names();
    assert_eq!(names.len(), 6);
    for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        let base = stq_msl_for(&cfg);
        for n in &names {
            assert!(
                !base.contains(&format!("kernel void {n}(")),
                "{n} leaked into stq.metal"
            );
            assert!(!kernel_names().contains(n));
        }
        // Stage 2 (baseline) handles any m_live: grid (N / 128, m_live), guard t >= m_live.
        let red = body(&base, "k_stq_k6_red_h128");
        assert!(red.contains("if (t >= m_live || col0 >= N || S == 0u) return;"));
    }
}

/// Offline `xcrun metal` with the `check_hygiene.sh` flags; returns `None` when the toolchain is absent.
fn offline_compile(path: &std::path::Path) -> Option<(bool, String)> {
    let probe = std::process::Command::new("xcrun")
        .args(["-sdk", "macosx", "--find", "metal"])
        .output()
        .ok()?;
    if !probe.status.success() {
        return None;
    }
    let out = std::process::Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-std=metal3.2",
            "-Wall",
            "-Wextra",
            "-Werror",
        ])
        .arg("-fno-fast-math")
        .arg("-c")
        .arg(path)
        .arg("-o")
        .arg(path.with_extension("air"))
        .output()
        .ok()?;
    Some((
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    ))
}

#[test]
fn wave4_libraries_compile_offline_with_zero_warnings() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/ref_audit/wave4_msl_test");
    std::fs::create_dir_all(&dir).unwrap();
    let libs = [
        (
            "wave4_k6_m6_35b.metal",
            wave4_k6_library_src(&ModelCfg::qwen4_35b()),
        ),
        (
            "wave4_k6_m6_125b.metal",
            wave4_k6_library_src(&ModelCfg::qwen38_125b()),
        ),
        ("wave4_mtp.metal", crate::wave4::wave4_mtp_msl()),
    ];
    for (name, src) in libs {
        let path = dir.join(name);
        std::fs::write(&path, src).unwrap();
        match offline_compile(&path) {
            None => eprintln!("note: xcrun metal unavailable; skipped offline compile of {name}"),
            Some((ok, stderr)) => assert!(ok && stderr.is_empty(), "{name}: {stderr}"),
        }
    }
}
