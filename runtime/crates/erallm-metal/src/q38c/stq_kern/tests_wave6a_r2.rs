//! 0-GPU tests for the ADR-0003 Metal Wave 6A Astra R2 fixes: open-time rejection of every batched-prefill conflict
//! (M2), the K6 prefill route running the unpack-once gate before the `k_stq_k6_mma_pf` lookup (M3), and the 32-bit
//! MSL element-index bounds of the whole-chunk MoE (m2).

use crate::model_cfg::ModelCfg;
use crate::wave2::{
    k6_dense_gate, k6_pf_route, open_cfg_w6, open_cfg_w6_model_at, w6_index_bounds,
    w6_require_batch, K6PfRoute, Wave6aCfg, ENV_FUSE, ENV_GDN, ENV_MEGA, ENV_MOE_HALF,
    ENV_PREFILL_M, ENV_PREFILL_PF, ENV_UNPACK_K6, ENV_W6_DENSE_SMEM, ENV_W6_PF_MOE2048,
    UNPACK_K6_MIN_M,
};
use erallm_runtime::RuntimeError;

type Lookup = std::collections::HashMap<String, String>;

fn env(kv: &[(&str, &str)]) -> Lookup {
    kv.iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn open_at(kv: &[(&str, &str)], base_m: usize) -> Result<(), String> {
    let m = env(kv);
    open_cfg_w6(
        |k| m.get(k).cloned().ok_or(std::env::VarError::NotPresent),
        base_m,
        8192,
        8192,
        None,
    )
    .map(|_| ())
}

const PF: [(&str, &str); 2] = [(ENV_W6_PF_MOE2048, "1"), (ENV_MOE_HALF, "1")];
const SMEM: [(&str, &str); 2] = [(ENV_W6_DENSE_SMEM, "1"), (ENV_UNPACK_K6, "1")];

fn with(
    base: &[(&'static str, &'static str)],
    extra: &[(&'static str, &'static str)],
) -> Vec<(&'static str, &'static str)> {
    base.iter().chain(extra).copied().collect()
}

#[test]
fn wave6a_r2_open_rejects_every_env_batch_prefill_conflict() {
    // R2 repro: `PF_MOE2048=1 + PREFILL_MOE_HALF=1 + Q38_FUSE=0` used to open, then run an 8-token prompt token by
    // token. Every env prerequisite of `can_batch_prefill_safe` is now an open `Err` naming the flag and the cause.
    for (extra, base_m, why) in [
        (vec![(ENV_FUSE, "0")], 256, "Q38_FUSE=0"),
        (vec![(ENV_MEGA, "1")], 2048, "Q38_MEGA"),
        (vec![(ENV_MEGA, "")], 2048, "Q38_MEGA"),
        (vec![(ENV_GDN, "r1")], 2048, "Q38_GDN"),
        (vec![(ENV_GDN, "f16w")], 2048, "Q38_GDN"),
        (vec![], 1, "rows <= 1"),
        (vec![(ENV_PREFILL_M, "1")], 2048, "rows <= 1"),
    ] {
        let e = open_at(&with(&PF, &extra), base_m).unwrap_err();
        assert!(
            e.contains(ENV_W6_PF_MOE2048) && e.contains(why),
            "{extra:?}: {e}"
        );
        assert!(e.contains("token by token"), "{e}");
        // The open path maps it to `RuntimeError::Config` before the device loads.
        assert!(matches!(
            Err::<(), _>(e).map_err(RuntimeError::Config),
            Err(RuntimeError::Config(_))
        ));
    }
    // Readers treat these as batched-compatible, so the Wave 6A open stays valid.
    for extra in [
        vec![(ENV_FUSE, "1")],
        vec![(ENV_MEGA, "0")],
        vec![(ENV_GDN, "f32r4")],
        vec![(ENV_GDN, "f32r8")],
    ] {
        assert!(open_at(&with(&PF, &extra), 256).is_ok(), "{extra:?}");
    }
    // `DENSE_SMEM=1` conflicts only once chunks reach the K6 unpack scope (`>= 256` rows).
    let e = open_at(&with(&SMEM, &[(ENV_FUSE, "0")]), 2048).unwrap_err();
    assert!(e.contains(ENV_W6_DENSE_SMEM) && e.contains(ENV_FUSE), "{e}");
    assert!(open_at(&with(&SMEM, &[(ENV_FUSE, "0")]), UNPACK_K6_MIN_M - 1).is_ok());
    // `Q38_PREFILL_PF=0` caps chunks at 32 rows, so K6 never reaches scope (R1 behavior kept).
    assert!(open_at(
        &with(&SMEM, &[(ENV_FUSE, "0"), (ENV_PREFILL_PF, "0")]),
        2048
    )
    .is_ok());
    // Without Wave 6A toggles the baseline keeps its silent token-by-token fallback.
    assert!(open_at(&[(ENV_FUSE, "0"), (ENV_MEGA, "1")], 2048).is_ok());
}

#[test]
fn wave6a_r2_loaded_model_gate_rejects_unmet_prerequisites() {
    let pf = Wave6aCfg {
        pf_moe2048: true,
        dense_smem: false,
        ..Default::default()
    };
    let smem = Wave6aCfg {
        pf_moe2048: false,
        dense_smem: true,
        ..Default::default()
    };
    for why in [
        "a layer without STQ prefill",
        "missing GDN prefill pipeline",
        "Q38_FUSE=0",
    ] {
        assert!(w6_require_batch(&pf, 8, Some(why))
            .unwrap_err()
            .contains(why));
        assert!(w6_require_batch(&smem, 256, Some(why)).is_err());
        assert!(w6_require_batch(&smem, 255, Some(why)).is_ok());
        assert!(w6_require_batch(&Wave6aCfg::default(), 2048, Some(why)).is_ok());
    }
    assert!(w6_require_batch(&pf, 2048, None).is_ok());
    // Wiring: open calls the loaded-model gate (Config) once with the reused GDN pipeline query, and prefill re-checks it.
    let step = include_str!("../../backend/step_support.rs");
    assert!(step.contains("let has_gdn_pf = query_gdn_prefill_pipeline(model);"));
    assert!(step.contains("w6_open_gate(model, has_gdn_pf, pf_tri)?;"));
    assert_eq!(
        step.matches("query_gdn_prefill_pipeline(").count(),
        1, // single call site in verify_loaded_model_and_ple reused through load_model_under_lock
    );
    let ex = include_str!("../../backend/spec_exec.rs");
    assert!(ex.contains(".map_err(RuntimeError::Config)"));
    let pp = &ex[ex.find("pub(crate) fn prefill_prefix_pure(").unwrap()..];
    let (gate, lp) = (
        pp.find("w6_batch_gate(model,").unwrap(),
        pp.find("for c in start..p {").unwrap(),
    );
    assert!(gate < lp);
}

#[test]
fn wave6a_r2_k6_route_runs_dense_gate_before_mma_pf_lookup() {
    let unmet = || Some("pipeline k_stq_k6_gemm_f16_smem_w6 missing".to_string());
    let m = UNPACK_K6_MIN_M;
    // R2 repro: `DENSE_SMEM=1`, `M = 256`, `k_stq_k6_mma_pf` absent -> fail fast, never the legacy M32 path.
    let mut called = false;
    let r = k6_pf_route(
        || {
            called = true;
            k6_dense_gate(true, true, m, true, unmet())
        },
        false,
    );
    assert!(called);
    assert!(r.unwrap_err().contains(ENV_W6_DENSE_SMEM));
    assert!(k6_pf_route(|| k6_dense_gate(true, true, m, true, unmet()), true).is_err());
    // Gate declines (Wave 2 only or out of scope) -> `*_pf` MMA if present, else legacy.
    let off = || k6_dense_gate(true, true, m, false, unmet());
    assert_eq!(k6_pf_route(off, true), Ok(K6PfRoute::MmaPf));
    assert_eq!(k6_pf_route(off, false), Ok(K6PfRoute::Legacy));
    assert_eq!(
        k6_pf_route(|| k6_dense_gate(true, true, m - 1, true, unmet()), false),
        Ok(K6PfRoute::Legacy)
    );
    for has in [false, true] {
        let ok = || k6_dense_gate(true, true, m, true, None);
        assert_eq!(k6_pf_route(ok, has), Ok(K6PfRoute::UnpackDone));
    }
    // The real dispatch entry (`Enc::stq_dense`) uses this route; the old short-circuit is gone.
    let ops = include_str!("../eng/enc_ops.rs");
    assert!(!ops.contains("self.use_pf(mt) && self.k.ps.contains_key(\"k_stq_k6_mma_pf\")"));
    let sd = &ops[ops.find("pub(crate) fn stq_dense(").unwrap()..];
    let (pf, route) = (
        sd.find("if self.use_pf(mt) {").unwrap(),
        sd.find("crate::wave2::k6_pf_route(dense, self.k.ps.contains_key(\"k_stq_k6_mma_pf\"))")
            .unwrap(),
    );
    assert!(pf < route && route < sd.find("k_stq_h128_pre").unwrap());
}

fn cfg_i(inter: usize) -> ModelCfg {
    let mut c = ModelCfg::qwen4_35b();
    (c.ne, c.topk, c.inter) = (512, 10, inter);
    c
}

#[test]
fn wave6a_r2_index_bounds_reject_u32_wrap() {
    // R2 repro: slot 16384 (of slot_cap 20480), pass 0, col0 0 -> `(slot * 2 + pass) * I` == 2^32 (wraps to slot 0).
    assert_eq!((16384u64 * 2) * 131072, 1u64 << 32);
    let e = w6_index_bounds(&cfg_i(131072), 2048).unwrap_err();
    assert!(e.contains("gate/up") && e.contains("u32::MAX"), "{e}");
    // Largest legal `I` (multiple of 128) at M = 2048, TOPK = 10: 2 * 20480 * I <= u32::MAX.
    let max_i = (u32::MAX as usize / (2 * 2048 * 10)) / 128 * 128;
    assert_eq!(max_i, 104832);
    assert!(w6_index_bounds(&cfg_i(max_i), 2048).is_ok());
    assert!(w6_index_bounds(&cfg_i(max_i + 128), 2048).is_err());
    // Smaller chunks keep the same `I` legal; real shapes stay far below the bound.
    assert!(w6_index_bounds(&cfg_i(131072), 1024).is_ok());
    for c in [ModelCfg::qwen4_35b(), ModelCfg::qwen38_125b()] {
        assert!(w6_index_bounds(&c, 2048).is_ok());
    }
    // Every other index class is checked too (`pd` / `xh_gu` via D, `h` via HC x D).
    let mut wide = ModelCfg::qwen4_35b();
    wide.d = 1 << 20;
    assert!(w6_index_bounds(&wide, 2048).is_err());
    // Open rejects it before load / scratch allocation; without `PF_MOE2048` the shape is not Wave 6A's concern.
    let m = env(&PF);
    let get = |k: &str| m.get(k).cloned().ok_or(std::env::VarError::NotPresent);
    let e = open_cfg_w6_model_at(get, 2048, 8192, 8192, &cfg_i(131072), None).unwrap_err();
    assert!(e.contains("u32::MAX"), "{e}");
    assert!(open_cfg_w6_model_at(get, 2048, 8192, 8192, &cfg_i(max_i), None).is_ok());
    let none = |_: &str| Err(std::env::VarError::NotPresent);
    assert!(open_cfg_w6_model_at(none, 2048, 8192, 8192, &cfg_i(131072), None).is_ok());
    // Scratch allocation re-checks before `W6MoePlan::new`.
    let scr = include_str!("../eng/scratch.rs");
    let (chk, plan) = (
        scr.find("crate::wave2::w6_index_bounds(cfg, mo)").unwrap(),
        scr.find("msl_prefill_wave6::W6MoePlan::new(cfg, mo)")
            .unwrap(),
    );
    assert!(chk < plan);
}

// ---- Astra R3: tail-merged rows (M1), non-STQ / pre-`Ready` gate (M2), latched `Q38_PREFILL_PF` (M3), `Q38_BMAX`
// MoE rows (M4), the two K6 `k_stq_k6_mma_pf`-absent branches (m1), and `STQ_GU_TILES` `uint` wrap (m2).

use crate::wave2::{
    parse_mscr, prefill_alloc_rows_for, w6_moe_alloc_rows, w6_preflight_stq, ENV_BMAX,
    ENV_TAIL_MERGE_MAX,
};

fn lookup(kv: &[(&str, &str)]) -> impl Fn(&str) -> Result<String, std::env::VarError> {
    let m = env(kv);
    move |k: &str| m.get(k).cloned().ok_or(std::env::VarError::NotPresent)
}

fn is_config(e: String) -> bool {
    matches!(
        Err::<(), _>(e).map_err(RuntimeError::Config),
        Err(RuntimeError::Config(_))
    )
}

#[test]
fn wave6a_r3_dense_smem_conflict_checked_at_tail_merged_rows() {
    // R3 repro: chunk 255 + `TAIL_MERGE_MAX=1` runs a merged 256-row chunk (K6 unpack scope) with `Q38_FUSE=0`.
    assert_eq!(prefill_alloc_rows_for(255, 1, true), UNPACK_K6_MIN_M);
    assert_eq!(prefill_alloc_rows_for(32, 1, false), 32); // `m` already capped at 32 by `prefill_m`
    assert_eq!(prefill_alloc_rows_for(1, 512, true), 1);
    let kv = with(&SMEM, &[(ENV_TAIL_MERGE_MAX, "1"), (ENV_FUSE, "0")]);
    let e = open_at(&kv, UNPACK_K6_MIN_M - 1).unwrap_err();
    assert!(
        e.contains(ENV_W6_DENSE_SMEM) && e.contains(ENV_FUSE) && e.contains("rows 256"),
        "{e}"
    );
    assert!(is_config(e));
    // Same chunk without the merge stays out of scope; `Q38_PREFILL_PF=0` caps the merged rows at 32.
    assert!(open_at(&with(&SMEM, &[(ENV_FUSE, "0")]), UNPACK_K6_MIN_M - 1).is_ok());
    assert!(open_at(&with(&kv, &[(ENV_PREFILL_PF, "0")]), UNPACK_K6_MIN_M - 1).is_ok());
    // Loaded-model gate judges the widest chunk the session runs (`s.prefill_rows`), not the base chunk.
    let ex = include_str!("../../backend/spec_exec.rs");
    let g = &ex[ex.find("pub(crate) fn w6_batch_gate(").unwrap()..];
    let g = &g[..g.find("\n}\n").unwrap()];
    assert!(g.contains("model.s.prefill_rows.max(allocated_prefill_m)"));
    assert!(g.contains("w6_require_batch(&model.s.w6cfg, run_m, unmet)"));
    // `prefill_alloc_rows` (scratch rows) and the open check share one formula.
    let pf = include_str!("../prefill.rs");
    assert!(pf.contains(
        "crate::wave2::prefill_alloc_rows_for(prefill_m(), tail_merge_max, prefill_pf_on())"
    ));
}

#[test]
fn wave6a_r3_non_stq_and_loaded_gate_never_promote_ready() {
    for kv in [PF.to_vec(), SMEM.to_vec()] {
        let e = w6_preflight_stq(lookup(&kv), false).unwrap_err();
        assert!(e.contains("STQ") && e.contains(".trellis"), "{e}");
        assert!(is_config(e));
        assert!(w6_preflight_stq(lookup(&kv), true).is_ok());
    }
    assert!(w6_preflight_stq(lookup(&[]), false).is_ok());
    assert!(w6_preflight_stq(lookup(&[(ENV_W6_PF_MOE2048, " 1")]), true).is_err());
    let step = include_str!("../../backend/step_support.rs");
    // Non-STQ: rejected from store metadata before the profile is inspected or the lock / load is entered.
    let lb = &step[step
        .find("pub(crate) fn load_metal_bundle_locked(")
        .unwrap()..];
    let (pre, insp, lock) = (
        lb.find("super::spec_exec::w6_preflight_store(").unwrap(),
        lb.find("inspect_process_profile(spec,").unwrap(),
        lb.find("load_model_under_lock(").unwrap(),
    );
    assert!(lb.find("validate_store_tensors(&store,").unwrap() < pre && pre < insp && insp < lock);
    // Loaded-model gate: inside the rolled-back `verify_loaded_model_and_ple` check, so `promote_ready` and the
    // device lease are reached only when it passes; the post-lease call is gone.
    let vf = &step[step.find("fn verify_loaded_model_and_ple(").unwrap()..];
    let vf = &vf[..vf.find("\n}\n").unwrap()];
    let gate = vf
        .find("w6_open_gate(model, has_gdn_pf, pf_tri)?;")
        .unwrap();
    assert!(gate < vf.find("Ok((verified, has_gdn_pf))").unwrap());
    assert!(vf.find("if check.is_err()").unwrap() > gate);
    let lu = &step[step.find("fn load_model_under_lock(").unwrap()..];
    let (verify, ready, lease) = (
        lu.find("verify_loaded_model_and_ple(").unwrap(),
        lu.find("locked.profile.promote_ready(verified_profile);")
            .unwrap(),
        lu.find("locked.acquire_device_lease();").unwrap(),
    );
    assert!(verify < ready && ready < lease);
    assert!(!step.contains("w6_batch_gate(&model, allocated_prefill_m"));
    let ex = include_str!("../../backend/spec_exec.rs");
    assert!(ex.contains(
        "batch_prefill_unmet(model, crate::prefill::prefill_m(), has_gdn_prefill_pipeline)"
    ));
    let pao = include_str!("../../backend/prefill_auto_open.rs");
    assert!(pao.contains("crate::wave2::w6_require_batch(&model.s.w6cfg, run_m, unmet)"));
    assert!(pao.contains("crate::eng::is_stq_store(store)"));
}

#[test]
fn wave6a_r3_latched_prefill_pf_wins_over_env() {
    let at = |kv: &[(&str, &str)], latched| {
        open_cfg_w6(lookup(kv), 2048, 8192, 8192, latched).map(|_| ())
    };
    // R3 repro: the process latched `Q38_PREFILL_PF=0`; the env now says `1` -> `Config`, not a load panic.
    let kv = with(&PF, &[(ENV_PREFILL_PF, "1")]);
    let e = at(&kv, Some(false)).unwrap_err();
    assert!(
        e.contains(ENV_W6_PF_MOE2048) && e.contains("latched") && e.contains("Q38_PREFILL_PF=0"),
        "{e}"
    );
    assert!(is_config(e));
    assert!(at(&kv, None).is_ok() && at(&kv, Some(true)).is_ok());
    // The latched value is the one the runtime uses, in both directions.
    assert!(at(&with(&PF, &[(ENV_PREFILL_PF, "0")]), Some(true)).is_ok());
    let smem = with(&SMEM, &[(ENV_FUSE, "0")]);
    assert!(at(&smem, Some(false)).is_ok()); // capped at 32 rows: K6 never in scope
    assert!(at(&with(&smem, &[(ENV_PREFILL_PF, "0")]), Some(true)).is_err());
    // `open_cfg_w6_model` (live) reads the latch; it mirrors `prefill_pf_on` once set.
    let w2 = include_str!("../wave2.rs");
    assert!(w2.contains("let latched = crate::prefill::prefill_pf_latched();"));
    let on = crate::prefill::prefill_pf_on();
    assert_eq!(crate::prefill::prefill_pf_latched(), Some(on));
}

#[test]
fn wave6a_r3_moe_rows_include_bmax_at_open() {
    assert_eq!(
        parse_mscr(Err(std::env::VarError::NotPresent)),
        Ok(crate::eng::MMAX)
    );
    assert_eq!(parse_mscr(Ok("2".into())), Ok(crate::eng::MMAX));
    assert_eq!(parse_mscr(Ok("2048".into())), Ok(2048));
    for bad in ["", " 8", "x", "-1"] {
        assert!(parse_mscr(Ok(bad.into())).unwrap_err().contains(ENV_BMAX));
    }
    assert_eq!(w6_moe_alloc_rows(1024, 2048), 2048);
    assert_eq!(w6_moe_alloc_rows(2048, crate::eng::MMAX), 2048);
    // R3 repro: chunk 1024 passes alone, but `Q38_BMAX=2048` makes `Scr` allocate 2048 MoE rows -> u32 wrap.
    let cfg = cfg_i(131072);
    let open = |kv: &[(&str, &str)]| open_cfg_w6_model_at(lookup(kv), 1024, 8192, 8192, &cfg, None);
    assert!(open(&PF).is_ok());
    let e = open(&with(&PF, &[(ENV_BMAX, "2048")]))
        .map(|_| ())
        .unwrap_err();
    assert!(e.contains("u32::MAX") && e.contains("M=2048"), "{e}");
    assert!(is_config(e));
    let e = open(&with(&PF, &[(ENV_BMAX, "abc")]))
        .map(|_| ())
        .unwrap_err();
    assert!(e.contains(ENV_BMAX), "{e}");
    // R4 M1: `mo * topk` fits usize (18446744073709551610), but `slot_cap + 32` overflows -> Config Err, no panic.
    let e = open(&with(&PF, &[(ENV_BMAX, "1844674407370955161")]))
        .map(|_| ())
        .unwrap_err();
    assert!(e.contains("overflows usize"), "{e}");
    assert!(is_config(e));
    // R4 m1: `DENSE_SMEM=1` alone also rejects malformed `Q38_BMAX=abc` at open with Config.
    let e = open(&with(&SMEM, &[(ENV_BMAX, "abc")]))
        .map(|_| ())
        .unwrap_err();
    assert!(e.contains(ENV_BMAX), "{e}");
    assert!(is_config(e));
    // Without Wave 6A toggles the baseline `bmax()` behavior is untouched.
    assert!(open(&[(ENV_BMAX, "2048")]).is_ok());
    // `Scr` allocates through the same helper using the open-validated `Q38_BMAX` rows (no env reread under Wave 6).
    let scr = include_str!("../eng/scratch.rs");
    assert!(scr.contains("let bmax_rows = scr_bmax_rows(&w6cfg, mscr);"));
    assert!(scr.contains(
        "crate::wave2::w6_moe_alloc_rows(crate::wave2::moe_rows_w6(alloc_m, &w6cfg), bmax_rows)"
    ));
    let w2 = include_str!("../wave2.rs");
    assert!(w2.contains("let bmax = if w6.any() {"));
    assert!(w2.contains("w6_moe_alloc_rows(alloc_m, bmax)"));
}

#[test]
fn wave6a_r3_k6_mma_pf_absent_branches() {
    let m = UNPACK_K6_MIN_M;
    // (a) `DENSE_SMEM=1`, M = 256, only `k_stq_k6_mma_pf` missing; `k_stq_k6_gemm_f16_smem_w6` + K6 scratch ready
    // (`unmet = None`) -> the Wave 6A TG-staged GEMM runs; the absent `*_pf` kernel is never consulted.
    let r = k6_pf_route(|| k6_dense_gate(true, true, m, true, None), false);
    assert_eq!(r, Ok(K6PfRoute::UnpackDone));
    // (b) `k_stq_k6_mma_pf` missing AND the staged pipeline or K6 scratch missing -> fail fast, never legacy M32.
    for why in [
        "pipeline k_stq_k6_gemm_f16_smem_w6 missing",
        "W2Scr::k6 unpack-once K6 scratch not allocated",
    ] {
        let r = k6_pf_route(
            || k6_dense_gate(true, true, m, true, Some(why.into())),
            false,
        );
        let e = r.unwrap_err();
        assert!(e.contains(ENV_W6_DENSE_SMEM) && e.contains(why), "{e}");
    }
}

#[test]
fn wave6a_r3_gu_tiles_u32_wrap_rejected() {
    // R3 repro: M = 8, TOPK = 1, D = I = 2^20 passes every element-index class, but
    // `STQ_GU_TILES = (D/16)(I/16) = 2^32` wraps to 0 as a `uint` MSL constant.
    let mut c = ModelCfg::qwen4_35b();
    (c.topk, c.d, c.inter) = (1, 1 << 20, 1 << 20);
    assert_eq!((c.d as u64 / 16) * (c.inter as u64 / 16), 1u64 << 32);
    let e = w6_index_bounds(&c, 8).unwrap_err();
    assert!(e.contains("STQ_GU_TILES"), "{e}");
    c.inter = (1 << 20) - 16; // (D/16)(I/16) = 2^32 - 2^16 fits
    assert!(w6_index_bounds(&c, 8).is_ok());
    // The Wave 6A up-pass trellis offset no longer reads the narrowed `uint STQ_GU_TILES`.
    let src = crate::stq_kern::wave6a_library_src(&ModelCfg::qwen4_35b());
    assert!(src.contains("ulong(STQ_IT_D) * ulong(STQ_OT_I) * 96ul"));
    let w6 = include_str!("msl_prefill_wave6.rs");
    assert!(!w6.contains("ulong(STQ_GU_TILES)"));
}
