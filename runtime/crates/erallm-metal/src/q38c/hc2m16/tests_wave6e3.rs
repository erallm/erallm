//! ADR-0003 Metal Wave 6E-3 0-GPU tests: `MTILE = 64` grids of `k_hc_w6_down_h16` (128 threads) /
//! `k_hc_w6_up_h16` (256 threads), clamped `B` rows read straight from device memory, single-write coverage of
//! `m_h16` / `xg_up` / `mixed` / `inj`, the K-loop free of threadgroup staging and barriers, one `A` unpack per
//! row tile and sub-block, and the offline compile of every row-pass variant.
use super::tests_wave6_hc::{frag, offline_compile, sm_index, tk_of};
use super::wave6_hc::{msl_with, DOWN_THREADS, MTILE, ROW_PASS, TG_SMEM_BYTES, UP_THREADS};

const MS: [usize; 10] = [1, 7, 16, 31, 32, 33, 63, 64, 65, 2048];

/// `(c0, M)` of every token tile of an `m`-row dispatch (`gy = ceil(m / MTILE)`).
fn tiles(m: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..m.div_ceil(MTILE)).map(move |y| (y * MTILE, (m - y * MTILE).min(MTILE)))
}

#[test]
fn w6e3_clamped_fragment_rows_cover_every_token_once() {
    assert_eq!(
        (MTILE, DOWN_THREADS, UP_THREADS, ROW_PASS),
        (64, 128, 256, 4)
    );
    for m in MS {
        // DOWN: 2 token groups per row group; UP: 2 token groups per stream. Both share `tk_of(c0 + mgi * 32, ..)`.
        let mut seen = vec![0u32; m];
        for (c0, mm) in tiles(m) {
            assert!(c0 < m && mm >= 1 && mm <= MTILE);
            for mgi in (0..2).filter(|g| g * 32 < mm) {
                for lane in 0..32 {
                    let (fm, fnn) = frag(lane);
                    for b in 0..4 {
                        for e in 0..2 {
                            let col = 8 * b + fnn + e;
                            let (raw, tk) = (c0 + mgi * 32 + col, tk_of(c0 + mgi * 32, col, m));
                            assert!(tk < m && (raw >= m || tk == raw), "M={m} raw={raw} tk={tk}");
                            // Clamped columns belong to the last tile only and are never stored (t >= M there).
                            assert!(raw < m || raw - c0 >= mm, "M={m} c0={c0} raw={raw}");
                            if fm == 0 && raw < m {
                                seen[raw] += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(
            seen.iter().all(|&c| c == 1),
            "M={m}: {:?}",
            &seen[..seen.len().min(70)]
        );
    }
}

#[test]
fn w6e3_down_epilogue_writes_every_m_h16_and_xg_up_once() {
    for m in MS {
        let (mut mh, mut xgu) = (vec![0u32; m * 64], vec![0u32; m * 2]);
        for (c0, mm) in tiles(m) {
            for mp in (0..2).take_while(|mp| mp * 32 < mm) {
                // The 2 SGs of token group `mp` fill the 32 x 64 tile exactly once.
                let mut cover = vec![0u32; TG_SMEM_BYTES / 4];
                for rb in [0usize, 32] {
                    for (lane, bl, i, e) in quad(4) {
                        cover[sm_index(lane, bl, i, e, (0, 64, rb))] += 1;
                    }
                }
                assert!(cover.iter().all(|&c| c == 1), "M={m} mp={mp}");
                for u in 0..16 {
                    for warp in 0..DOWN_THREADS / 32 {
                        let ts: Vec<usize> = (0..32)
                            .map(|ln| mp * 32 + ((warp * 32 + ln + DOWN_THREADS * u) >> 6))
                            .collect();
                        assert!(
                            ts.iter().all(|&t| t == ts[0]),
                            "warp-uniform break / simd_sum"
                        );
                        if ts[0] >= mm {
                            continue;
                        }
                        for ln in 0..32 {
                            let r = (warp * 32 + ln + DOWN_THREADS * u) & 63;
                            mh[(c0 + ts[0]) * 64 + r] += 1;
                        }
                        xgu[(c0 + ts[0]) * 2 + (((warp * 32 + DOWN_THREADS * u) & 63) >> 5)] += 1;
                    }
                }
            }
        }
        assert!(mh.iter().chain(&xgu).all(|&c| c == 1), "M={m}");
    }
}

/// `(lane, bl, i, e)` of every fragment element of `nb` token tiles x 4 row tiles.
fn quad(nb: usize) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    (0..32).flat_map(move |l| {
        (0..nb).flat_map(move |bl| (0..4).flat_map(move |i| [0, 1].map(|e| (l, bl, i, e))))
    })
}

#[test]
fn w6e3_up_epilogue_writes_every_mixed_and_inj_once() {
    for m in MS {
        let (mut mixed, mut inj) = (vec![0u32; m * 32], vec![0u32; m * 4]);
        for (c0, mm) in tiles(m) {
            assert!(mm * 4 <= UP_THREADS, "inj in one pass");
            for mp in (0..4).take_while(|mp| mp * 16 < mm) {
                // The 4 stream SGs of token group `mp >> 1` fill the 4 x 16 x 32 tile exactly once.
                let mut cover = vec![0u32; TG_SMEM_BYTES / 4];
                for st in 0..4 {
                    for (lane, bl, i, e) in quad(2) {
                        cover[sm_index(lane, bl, i, e, (st * 16, 32, 0))] += 1;
                    }
                }
                assert!(cover.iter().all(|&c| c == 1), "M={m} mp={mp}");
                for e in (0..2).flat_map(|u| (0..UP_THREADS).map(move |tid| tid + UP_THREADS * u)) {
                    let t = mp * 16 + (e >> 5);
                    if t < mm {
                        mixed[(c0 + t) * 32 + (e & 31)] += 1;
                    }
                }
            }
            for tid in (0..UP_THREADS).filter(|&tid| tid < mm * 4) {
                inj[(c0 + (tid >> 2)) * 4 + (tid & 3)] += 1;
            }
        }
        assert!(mixed.iter().chain(&inj).all(|&c| c == 1), "M={m}");
    }
}

/// Body of the `gg` K loop of kernel `name` (from the loop header to the epilogue `rsw`).
fn k_loop<'a>(src: &'a str, name: &str) -> &'a str {
    let k = &src[src.find(&format!("kernel void {name}(")).unwrap()..];
    let a = k.find("for (uint gg = 0u;").unwrap();
    &k[a..a + k[a..].find("const uint rsw").unwrap()]
}

#[test]
fn w6e3_k_loop_has_no_tg_staging_and_one_unpack_per_row_tile() {
    for (d, low) in [(2048usize, 256usize), (2560, 320)] {
        for rp in [1usize, 2, 4] {
            let src = msl_with(d, low, 1e-6, rp);
            assert_eq!(
                src.matches("threadgroup_barrier").count(),
                2 + 2 * 2,
                "wr_norm 2, down 2, up 2"
            );
            for (name, ld) in [("k_hc_w6_down_h16", "FH"), ("k_hc_w6_up_h16", "FLOW")] {
                let body = k_loop(&src, name);
                assert!(
                    !body.contains("threadgroup") && !body.contains("sm["),
                    "{name} rp={rp}"
                );
                // 4 row tiles x 8 sub-blocks: exactly 32 unpacks, 8 x 4 B loads per pass, 128 MMAs per group.
                assert_eq!(
                    body.matches(".thread_elements()[0] = half((w").count(),
                    32,
                    "{name} rp={rp}"
                );
                let bl = format!(
                    ".thread_elements()[0] = {}[tk",
                    if ld == "FH" { "nh" } else { "mh" }
                );
                assert_eq!(
                    body.matches(bl.as_str()).count(),
                    32 * 4 / rp,
                    "{name} rp={rp}"
                );
                assert_eq!(
                    body.matches("simdgroup_multiply_accumulate").count(),
                    128,
                    "{name} rp={rp}"
                );
                assert!(
                    body.contains(&format!("[tk30 * {ld} + kg + 56u]")) && !body.contains("xs[")
                );
            }
        }
        let src = msl_with(d, low, 1e-6, ROW_PASS);
        for b in 0..4 {
            for e in 0..2 {
                let want = format!(
                    "const uint tk{b}{e} = min(c0 + mgi * 32u + {}u + fn, M_tot - 1u);",
                    8 * b + e
                );
                assert_eq!(src.matches(want.as_str()).count(), 2, "{want}");
            }
        }
        assert!(
            src.contains("const uint c0 = tgp.y * 64u;") && src.contains("min(M_tot - c0, 64u)")
        );
    }
    let enc = include_str!("../eng/enc_wave6c.rs");
    for k in [
        "tg(w6c::DOWN_THREADS)",
        "tg(w6c::UP_THREADS)",
        "tg(w6c::WR_NORM_THREADS)",
    ] {
        assert!(enc.contains(k), "{k}");
    }
    assert!(
        enc.contains("mt.div_ceil(w6c::MTILE)")
            && enc.contains("max_total_threads_per_threadgroup")
    );
}

#[test]
fn w6e3_every_row_pass_variant_compiles_offline() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../target/ref_audit/wave6e3_msl_test");
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = crate::model_cfg::ModelCfg::qwen4_35b();
    // `ROW_PASS = 4` is compiled by the default `wave6_hc.metal` hygiene check; cover the other variants here.
    for rp in [1usize, 2] {
        let path = dir.join(format!("wave6_hc_rp{rp}.metal"));
        std::fs::write(&path, msl_with(cfg.d, cfg.hc_lr, cfg.eps, rp)).unwrap();
        match offline_compile(&path) {
            None => eprintln!("note: xcrun metal unavailable; skipped offline compile rp={rp}"),
            Some((ok, stderr)) => assert!(ok && stderr.is_empty(), "rp={rp}: {stderr}"),
        }
    }
}

#[test]
fn w6e3_index_bounds_uses_actual_rows_and_guards_pre_clamp_tile_row() {
    use super::wave6_hc_cfg::{index_bounds, HcPfLayout};
    // Tail clamp invariant: MTILE=64 clamps tail loads to M_tot - 1, so rows=203360 (n_bytes = 4,294,963,200 <= u32::MAX)
    // must remain accepted rather than rejected via 64-row padding (203392 -> 4,295,639,040).
    let l = HcPfLayout::try_new(2560, 320, 203_360).unwrap();
    assert_eq!(l.n_bytes, 4_294_963_200);
    assert!(index_bounds(2560, 320, 203_360).is_ok());
    let err = index_bounds(2560, 320, 203_361).unwrap_err();
    assert!(err.contains("n bytes") && err.contains("u32::MAX"), "{err}");
    // Pre-clamp `c0 + 63` overflow still rejected cleanly even with tiny synthetic dims.
    let err_pad = index_bounds(0, 0, usize::MAX).unwrap_err();
    assert!(err_pad.contains("pre-clamp tile row"), "{err_pad}");
}
