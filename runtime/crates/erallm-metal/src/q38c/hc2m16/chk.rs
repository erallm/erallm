use super::*;

#[test]
fn hc2m16_dual_arch_msl_codegen_125b_and_35b() {
    let m8_35 = msl_mma8_for(2048, 256, 1e-6);
    assert!(m8_35.contains("FD    = 2048u"));
    assert!(m8_35.contains("FH    = 8192u"));
    assert!(m8_35.contains("FLOW  = 256u"));
    assert!(m8_35.contains("SLICE = 512u"));
    assert!(m8_35.contains("NG_SL = 8u"));
    assert!(m8_35.contains("RT_N  = 4u"));
    assert!(m8_35.contains("NWIN  = 2u"));
    assert!(m8_35.contains("kernel void k_hc2_nd_a8_mma8("));
    assert!(m8_35.contains("kernel void k_hc2_mo_a8_mma8("));
    assert!(m8_35.contains("kernel void k_hc2_nd_a8_m1("));
    assert!(m8_35.contains("kernel void k_hc2_mo_a8_m1("));

    let m16_35 = msl_for(2048, 256, 1e-6);
    assert!(m16_35.contains("FD    = 2048u"));
    assert!(m16_35.contains("FH    = 8192u"));
    assert!(m16_35.contains("FLOW  = 256u"));
    assert!(m16_35.contains("kernel void k_hc2_nd_a8_mma16("));
    assert!(m16_35.contains("kernel void k_hc2_mo_a8_mma16("));

    let m8_125 = msl_mma8();
    assert!(
        m8_125.contains("FD    = 2560u")
            && m8_125.contains("FLOW  = 320u")
            && m8_125.contains("RT_N  = 5u")
    );
    assert!(
        m8_125.contains("kernel void k_hc2_nd_a8_m1(")
            && m8_125.contains("kernel void k_hc2_mo_a8_m1(")
    );
    let hc2_35 = crate::hc2::msl_for(2048, 256, 1e-6);
    assert!(hc2_35.contains("FD = 2048u, FNST = 4u, FH = 8192u, FLOW = 256u, NCH = 8u;"));
}

#[test]
fn hc2_m1_mma8_lane_xor_reduction_exact() {
    // Verify CPU emulation of k_hc2_{nd,mo}_a8_m1 lane mapping (fm, fn) + xor-1/xor-8 reduction
    // against direct row-major 8x64 uint8 quantized dot + group sum.
    let mut st = 0x517cc1b727220a95u64;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let mut w_rm = [[0u8; 64]; 8];
    for r in 0..8 {
        for k in 0..64 {
            w_rm[r][k] = (next() & 255) as u8;
        }
    }
    let x: Vec<f32> = (0..64)
        .map(|_| ((next() % 2001) as f32 / 1000.0) - 1.0)
        .collect();
    // Pack 8x64 into 2 x 32-lane MMA8 chunks (same layout as mma8::repack / hc2m16)
    let mut wp = [[[0u8; 8]; 32]; 2];
    for cc in 0..2 {
        for lane in 0..32 {
            let qid = lane >> 2;
            let fm = (qid & 4) + ((lane >> 1) & 3);
            let fn_ = ((qid & 2) << 1) + ((lane & 1) << 1);
            for b in 0..4 {
                wp[cc][lane][2 * b] = w_rm[fm][cc * 32 + b * 8 + fn_];
                wp[cc][lane][2 * b + 1] = w_rm[fm][cc * 32 + b * 8 + fn_ + 1];
            }
        }
    }
    // Emulate per-lane dot + sx accumulation and xor-1 / xor-8 reduction
    let mut q = [0.0f32; 32];
    let mut sx = [0.0f32; 32];
    for lane in 0..32 {
        let qid = lane >> 2;
        let fn_ = ((qid & 2) << 1) + ((lane & 1) << 1);
        for cc in 0..2 {
            let mut lq = 0.0f32;
            let mut lsx = 0.0f32;
            for b in 0..4 {
                let k0 = cc * 32 + b * 8 + fn_;
                lq = (wp[cc][lane][2 * b] as f32).mul_add(x[k0], lq);
                lq = (wp[cc][lane][2 * b + 1] as f32).mul_add(x[k0 + 1], lq);
                lsx += x[k0] + x[k0 + 1];
            }
            q[lane] += lq;
            sx[lane] += lsx;
        }
    }
    let q1: Vec<f32> = (0..32).map(|l| q[l] + q[l ^ 1]).collect();
    let q2: Vec<f32> = (0..32).map(|l| q1[l] + q1[l ^ 8]).collect();
    let s1: Vec<f32> = (0..32).map(|l| sx[l] + sx[l ^ 1]).collect();
    let s2: Vec<f32> = (0..32).map(|l| s1[l] + s1[l ^ 8]).collect();
    let sx_ref: f64 = x.iter().map(|&v| v as f64).sum();
    let mut seen = [false; 8];
    for lane in 0..32 {
        if (lane & 9) == 0 {
            let qid = lane >> 2;
            let fm = (qid & 4) + ((lane >> 1) & 3);
            seen[fm] = true;
            let q_ref: f64 = (0..64).map(|k| (w_rm[fm][k] as f64) * (x[k] as f64)).sum();
            assert!(
                (q2[lane] as f64 - q_ref).abs() < 1e-3,
                "row {fm}: got {} ref {q_ref}",
                q2[lane]
            );
            assert!(
                (s2[lane] as f64 - sx_ref).abs() < 1e-4,
                "sx row {fm}: got {} ref {sx_ref}",
                s2[lane]
            );
        }
    }
    assert!(
        seen.iter().all(|&b| b),
        "all 8 rows must be covered by (lane & 9) == 0"
    );
}
