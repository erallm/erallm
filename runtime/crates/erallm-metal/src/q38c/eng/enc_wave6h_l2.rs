//! Wave 6L-2 Wave 6H host helpers split out of `enc_wave6h.rs`: Split-K / `in_proj_{a,b}` fusion gates and the
//! opt-in MMA8 `k_plekv_w6h_m*` PLE KV dispatch.
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn w6h_mix_out_splitk_ok(
    rate_n: usize,
    m_n: usize,
    d: usize,
    sk: usize,
    k6_gemv: bool,
    k6_splitk: bool,
    mt: usize,
    w4_k6_on: bool,
) -> bool {
    rate_n == 96
        && m_n == d
        && sk > 1
        && k6_gemv
        && k6_splitk
        && ((1..=3).contains(&mt) || w4_k6_on)
}

pub(super) fn w6h_gdn_ab_fusable(m: &M, cfg: &crate::model_cfg::ModelCfg) -> bool {
    let ab_cols = 2 * cfg.gdn_vh;
    !m.fr
        && m.bits == 8
        && m.gs == 128
        && m.k == cfg.d
        && m.n == ab_cols
        && cfg.gdn_ch() + cfg.gdn_vd() + ab_cols == cfg.gdn_proj()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_cfg::ModelCfg;

    fn dummy_ab(n: usize, k: usize) -> M {
        M {
            q: 0,
            sb: 0,
            n,
            k,
            bits: 8,
            gs: 128,
            sg: 0,
            fr: false,
        }
    }

    #[test]
    fn w6h_gdn_ab_fusable_enforces_exact_output_rows() {
        for cfg in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
            let exact = 2 * cfg.gdn_vh;
            assert!(w6h_gdn_ab_fusable(&dummy_ab(exact, cfg.d), &cfg));
            assert!(!w6h_gdn_ab_fusable(&dummy_ab(exact + 16, cfg.d), &cfg));
            assert!(!w6h_gdn_ab_fusable(&dummy_ab(exact - 16, cfg.d), &cfg));
            assert!(!w6h_gdn_ab_fusable(&dummy_ab(0, cfg.d), &cfg));
            assert!(!w6h_gdn_ab_fusable(&dummy_ab(exact, cfg.d + 128), &cfg));
        }
    }

    #[test]
    fn w6h_mix_out_splitk_gate_falls_back_on_masked_m4_to_6() {
        assert!(w6h_mix_out_splitk_ok(
            96, 2048, 2048, 4, true, true, 3, false
        ));
        assert!(w6h_mix_out_splitk_ok(
            96, 2048, 2048, 4, true, true, 6, true
        ));
        // Masked M = 4..6 disables Wave 4 K6 GEMV (`w4_k6_on == false`), falling back to `w6h_hc_write`.
        assert!(!w6h_mix_out_splitk_ok(
            96, 2048, 2048, 4, true, true, 6, false
        ));
        assert!(!w6h_mix_out_splitk_ok(
            96, 2048, 2048, 1, true, true, 1, false
        ));
    }
}

impl<'a> Enc<'a> {
    /// Wave 6L-2 `ERALLM_METAL_WAVE6_DECODE=1` PLE KV projection (`k_plekv_w6h_m{mt}`, 0-ULP across `M = 1..6`) for
    /// 8-bit `gs = 64` affine `p.kv` at `mt <= MMAX`; returns `false` (caller keeps the baseline path) otherwise.
    pub(crate) fn w6h_ple_kv(
        &self,
        s: &Scr,
        a: &BufferRef,
        m: &M,
        ctl: (&BufferRef, u64),
        mt: usize,
    ) -> bool {
        let Some(w6h) = s.w6h.as_ref() else {
            return false;
        };
        if mt == 0 || mt > MMAX || m.fr || m.bits != 8 || m.gs != 64 {
            return false;
        }
        crate::stq_kern::wave6h_cfg::ple_kv_bounds(m.n, m.k, (m.q, m.sb), a.length())
            .unwrap_or_else(|e| panic!("ERALLM_METAL_WAVE6_DECODE=1: {e}"));
        assert!(
            (4 * mt * m.k) as u64 <= s.emb.length() && (4 * mt * m.n) as u64 <= s.proj.length(),
            "ERALLM_METAL_WAVE6_DECODE=1: k_plekv_w6h M={mt} n={} k={} exceeds emb/proj scratch",
            m.n,
            m.k
        );
        let kn = format!("k_plekv_w6h_m{mt}");
        let e = self.b(&kn);
        e.set_compute_pipeline_state(w6h.pipe(&kn));
        for (i, (b, o)) in [(a, m.q), (a, m.sb), (&*s.emb, 0u64), (&*s.proj, 0), ctl]
            .iter()
            .enumerate()
        {
            e.set_buffer(i as u64, Some(b), *o);
        }
        let c = [m.n as u32, m.k as u32, (self.ian.get() != 0) as u32, 0u32];
        e.set_bytes(5, 16, c.as_ptr() as *const _);
        e.dispatch_thread_groups(
            g1(crate::stq_kern::wave6h_cfg::ple_tgs(m.n)),
            MTLSize::new(crate::stq_kern::wave6h_cfg::ple_threads(), 1, 1),
        );
        true
    }
}
