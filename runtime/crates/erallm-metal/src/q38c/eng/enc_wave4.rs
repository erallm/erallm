//! ADR-0003 Metal Wave 4 host side: the Wave 4 pipeline binding (`Kern::bind_wave4`), the K6 `M = 4..=6` GEMV gate,
//! and the MTP draft-chain control-block dispatch. With both toggles unset nothing here compiles or dispatches.

use super::*;
use crate::wave4::{self, Wave4Cfg, WAVE4_MTP_KERNELS};

impl Kern {
    /// Compile the Wave 4 libraries `w4` enables (no-op with both toggles unset): `wave4_k6_m6.metal` for
    /// `ERALLM_METAL_K6_M6=1`, `wave4_mtp.metal` for `ERALLM_METAL_MTP_MAX_DRAFTS > 2`.
    pub fn bind_wave4(&mut self, dev: &Device, w4: &Wave4Cfg) {
        let mut libs: Vec<(String, Vec<String>)> = Vec::new();
        if w4.k6_m6 {
            libs.push((
                crate::stq_kern::wave4_k6_library_src(crate::model_cfg::global_cfg()),
                crate::stq_kern::wave4_k6_kernel_names(),
            ));
        }
        if w4.mtp_chain() {
            libs.push((
                wave4::wave4_mtp_msl(),
                WAVE4_MTP_KERNELS.iter().map(|n| n.to_string()).collect(),
            ));
        }
        if libs.is_empty() {
            return;
        }
        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(false);
        for (src, names) in libs {
            let lib = dev
                .new_library_with_source(&src, &opts)
                .unwrap_or_else(|e| panic!("Wave 4 MSL: {e}"));
            for n in names {
                let f = lib
                    .get_function(&n, None)
                    .unwrap_or_else(|e| panic!("{n}: {e}"));
                let p = dev
                    .new_compute_pipeline_state_with_function(&f)
                    .unwrap_or_else(|e| panic!("{n}: {e}"));
                self.ps.insert(n, p);
            }
        }
    }
}

impl<'a> Enc<'a> {
    /// Wave 4 K6 gate: `ERALLM_METAL_K6_M6=1`, `M in 4..=6`, unmasked step (the legacy masked R51 runner keeps its
    /// dual-gated MMA so a masked `w <= 3` step never pays for 6 rows).
    pub(crate) fn w4_k6_gemv_on(&self, s: &Scr, mt: usize) -> bool {
        wave4::k6_m6_eligible(s.w4cfg.k6_m6, mt, self.mact_state() == 0)
    }

    /// `k_w4_mtp_ctlx`: copy control block `c2` (the `d2` block) to the reserved tail block of draft `d_k`
    /// (`k in 3..=5`) with position `ctl[c2].pos + k - 2`. Returns that block for the MTP layer's `St::c`.
    pub(crate) fn w4_chain_ctl(&self, s: &Scr, c2: usize, k: usize) -> usize {
        let blk = wave4::chain_ctl_block(nslot(), k);
        self.run_u32(
            "k_w4_mtp_ctlx",
            &[
                (&s.ctl, (4 * CTLW * c2) as u64),
                (&s.ctl, (4 * CTLW * blk) as u64),
            ],
            (2, (k - 2) as u32),
            &[],
            1,
            32,
        );
        blk
    }
}
