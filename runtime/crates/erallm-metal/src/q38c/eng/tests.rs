use super::*;

#[cfg(test)]
mod serve_mtp_tests {
    use super::serve_args_have_mtp;
    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }
    #[test]
    fn serve_mtp_flag_scan_skips_flag_values() {
        assert!(serve_args_have_mtp(&v(&[
            "--checkpoint",
            "/m",
            "--speculative"
        ])));
        assert!(serve_args_have_mtp(&v(&[
            "--speculative",
            "--port",
            "8080"
        ])));
        assert!(!serve_args_have_mtp(&v(&[
            "--served-name",
            "--speculative"
        ])));
        assert!(!serve_args_have_mtp(&v(&[
            "--host",
            "--speculative",
            "--port",
            "1"
        ])));
        assert!(!serve_args_have_mtp(&v(&[
            "--checkpoint",
            "/m",
            "--prefill-m",
            "32"
        ])));
        assert!(serve_args_have_mtp(&v(&[
            "--served-name=x",
            "--speculative"
        ])));
        assert!(!serve_args_have_mtp(&v(&["--mtp"])));
    }

    #[test]
    fn pf_dispatch_gate_isolates_decode_bgen_bmtp_from_prefill() {
        use super::pf_dispatch_eligible;
        // Single-stream decode M=1..6, batched decode B=8 (step_b), and batched MTP B=4,M=2 (step_m): NEVER eligible.
        for mt in [1usize, 2, 3, 6, 7, 8, 16, 256] {
            assert!(
                !pf_dispatch_eligible(false, mt, true),
                "decode/batched-decode mt={mt} must not select *_pf"
            );
            assert!(
                !pf_dispatch_eligible(false, mt, false),
                "decode/batched-decode mt={mt} pf_off"
            );
        }
        // Prompt prefill: eligible strictly when pf_env_on && logical_mt > 6.
        for mt in 1..=6usize {
            assert!(
                !pf_dispatch_eligible(true, mt, true),
                "small prefill tail mt={mt} must stay on legacy"
            );
        }
        for mt in [7usize, 8, 16, 32, 256] {
            assert!(
                pf_dispatch_eligible(true, mt, true),
                "prefill mt={mt} should select *_pf"
            );
            assert!(
                !pf_dispatch_eligible(true, mt, false),
                "prefill mt={mt} with Q38_PREFILL_PF=0"
            );
        }
    }
}

#[cfg(test)]
mod eos_tests {
    use super::*;
    const E: [u32; 2] = [248046, 248044];
    #[test]
    fn prompt_eos_ignored() {
        // EOS inside the prompt (p = 4) never stops; the first generated one does
        let t = [1, 248044, 2, 3, 7, 248046, 9, 248044];
        assert_eq!(first_eos(&t, 4, &E), Some(5));
        assert_eq!(first_eos(&t, 6, &E), Some(7));
        assert_eq!(first_eos(&t[..5], 4, &E), None);
        assert_eq!(first_eos(&t, 4, &[]), None); // --ignore-eos
    }
    #[test]
    fn stop_protocol_never() {
        let s = EosStop::default();
        assert!(!s.never(9)); // encoder still running
        s.encoded(7);
        assert!(!s.never(9));
        s.finish(7);
        assert!(!s.never(7)); // token 7 comes from step 6, encoded
        assert!(s.never(8)); // step 7 was never encoded
        s.raise();
        assert!(s.stopped());
    }
}

#[cfg(test)]
mod gpu_guard_tests {
    use super::*;
    // pure policy only: no Metal device is opened by these tests
    #[test]
    fn wait_host_off_by_default() {
        assert_eq!(gpu_wait_host_policy(None, false).0, false);
        assert_eq!(gpu_wait_host_policy(Some("0"), false).0, false);
    }
    #[test]
    fn wait_host_opt_in() {
        assert_eq!(gpu_wait_host_policy(Some("1"), false).0, true);
    }
    #[test]
    fn wait_host_refused_under_validation() {
        let (on, w) = gpu_wait_host_policy(Some("1"), true);
        assert!(!on);
        assert!(w.unwrap().contains("refused"));
    }
    #[test]
    fn validation_env_detect() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| {
                pairs
                    .iter()
                    .find(|(a, _)| *a == k)
                    .map(|(_, v)| v.to_string())
            }
        };
        assert!(metal_validation_env(&env(&[(
            "MTL_SHADER_VALIDATION",
            "1"
        )])));
        assert!(metal_validation_env(&env(&[("MTL_DEBUG_LAYER", "1")])));
        assert!(!metal_validation_env(&env(&[(
            "MTL_SHADER_VALIDATION",
            "0"
        )])));
        assert!(!metal_validation_env(&env(&[])));
    }
    #[test]
    fn extract_text_config_supports_nested_and_flat() {
        let nested = serde_json::json!({"model_type": "qwen4_exp", "text_config": {"hidden_size": 2048, "num_hidden_layers": 32}});
        assert_eq!(extract_text_config(&nested)["hidden_size"], 2048);
        let flat = serde_json::json!({"model_type": "qwen4_exp_text", "hidden_size": 2048, "num_hidden_layers": 32});
        assert_eq!(extract_text_config(&flat)["hidden_size"], 2048);
    }
    #[test]
    fn mma8_all_prefill_widths_resolve_to_compiled_cfgs() {
        let compiled: std::collections::HashSet<String> =
            mma8_cfgs().into_iter().map(|c| c.name()).collect();
        let max_ck = mscr().min(8);
        for mt in 1..=32usize {
            let c = crate::mma8::cfg(2560, 12800, mt);
            if c.mt > max_ck && !(mma16_fits(&c) && compiled.contains(&c.name())) {
                for c0 in (0..c.mt).step_by(max_ck) {
                    let cc = mma8_chunk_n(&c, c0, max_ck);
                    assert!(
                        compiled.contains(&cc.name()),
                        "mt={mt} chunk c0={c0} -> {} missing from mma8_cfgs() (mscr={}, bmax={})",
                        cc.name(),
                        mscr(),
                        bmax()
                    );
                }
            } else {
                assert!(
                    compiled.contains(&c.name()),
                    "mt={mt} direct {} missing from mma8_cfgs() (mscr={}, bmax={})",
                    c.name(),
                    mscr(),
                    bmax()
                );
            }
        }
    }
}
