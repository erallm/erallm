//! ADR-0003 Metal Wave 6E-1 (`ERALLM_METAL_WAVE6_QSA_MASKED=1`, default off): block-masked FlashAttention-2 QSA
//! prefill (`BQ = 64`, `BK = 32`, register-resident FP32 Q / O fragments, BF16 K / V tiles) replacing both
//! `k_attn_pf_dense` and `k_attn_pf_qsa_g` while the attended context stays `<= W6E_QSA_MASKED_MAX_KV` keys.
//! Sparse QSA sub-batches first build a per-row pool bitmask (`qmask`) and a per-tile key-block table (`skip`) with
//! `k_qsa_pf_mask_w6e`; `k_attn_pf_qsa_masked_w6e` then walks only the visible 32-key blocks. Wave 6F-1: the masks
//! of every eligible sub-batch accumulate chunk-locally (`W6E_MASK_ROWS = PREFILL_M_MAX` rows), and ONE masked
//! dispatch covers the whole eligible prefix ([`sparse_eligible_prefix`]) instead of one 16-TG dispatch per 64 rows.
//!
//! No-Silent-Fallback contract: the toggle is parsed strictly (raw exact match); with it off nothing compiles,
//! allocates or dispatches. With it on, env conflicts fail at preflight (before any lock), model shape / 32-bit MSL
//! index bounds fail at open (before any q38c global is mutated), and a missing pipeline / scratch panics at
//! dispatch. Above `W6E_QSA_MASKED_MAX_KV` the sparse path deliberately keeps `k_attn_pf_qsa_g` (per-token gather
//! touches `4 topk` keys instead of scanning the whole context; Sushi `QSA_GATHER_MIN_KV_DEFAULT`).

/// Env toggle (strict `0|1`, default off).
pub const ENV_W6E_QSA_MASKED: &str = "ERALLM_METAL_WAVE6_QSA_MASKED";
/// Largest context (`pos + rows` of a dispatch) the masked kernel serves; also sizes the bitmask / skip scratch.
pub const W6E_QSA_MASKED_MAX_KV: usize = 8192;
/// Q-tile rows per threadgroup.
pub const W6E_BQ: usize = 64;
/// Keys per K / V block.
pub const W6E_BK: usize = 32;
/// Head dim the kernel is written for.
pub const W6E_HD: usize = 256;
/// `u32` pool words per `qmask` row (`8192 / 4 / 32 = 64`, i.e. 2048 four-key pools).
pub const W6E_NPW: usize = W6E_QSA_MASKED_MAX_KV / 4 / 32;
/// `skip` bytes per Q tile (one per 32-key block).
pub const W6E_SKIP_STRIDE: usize = W6E_QSA_MASKED_MAX_KV / W6E_BK;
/// Maximum chunk rows supported by Wave 6E chunk-local mask / skip scratch (`PREFILL_M_MAX = 4096`).
pub const W6E_MAX_M: usize = crate::prefill::PREFILL_M_MAX;
/// `qmask` rows ceiling (one whole prefill chunk, chunk-local row index).
pub const W6E_MASK_ROWS: usize = W6E_MAX_M;
/// `skip` tiles ceiling (Q tiles of one whole prefill chunk; tile `i` = QSA sub-batch `sub_off = 64 i`).
pub const W6E_SKIP_TILES: usize = W6E_MASK_ROWS.div_ceil(W6E_BQ);
/// Mask builder kernel (legacy sub-batch `s.isel` -> `qmask`/`skip`).
pub const W6E_MASK_KERNEL: &str = "k_qsa_pf_mask_w6e";
/// Attention kernel (reads the KV cache, so it also gets a `_kb` copy under `kvb_mtp`).
pub const W6E_ATTN_KERNEL: &str = "k_attn_pf_qsa_masked_w6e";
/// Wave 6L-1 exact `dot(float4)` + `simd_sum` indexer score kernel (packed dynamic stride into `s.isc`).
pub const W6E_IX_SCORE_KERNEL: &str = "k_ix_score_w6e";
/// Wave 6L-1 fused radix top-k -> `qmask` kernel (bypassing `s.isel`, zero device atomics; threadgroup atomic histogram).
pub const W6E_IX_TOPK_MASK_KERNEL: &str = "k_ix_topk_mask_w6e";
/// Wave 6L-1 per-tile `skip` builder from chunk-local `qmask`.
pub const W6E_IX_SKIP_KERNEL: &str = "k_ix_skip_w6e";
/// All Wave 6E/6L kernels compiled into `wave6e_qsa.metal`.
pub const W6E_KERNELS: [&str; 5] = [
    W6E_MASK_KERNEL,
    W6E_ATTN_KERNEL,
    W6E_IX_SCORE_KERNEL,
    W6E_IX_TOPK_MASK_KERNEL,
    W6E_IX_SKIP_KERNEL,
];

/// Required threadgroup thread count for a Wave 6E/6L kernel (`128` for `k_ix_score_w6e`, `256` otherwise).
pub fn required_threads(name: &str) -> u64 {
    if name == W6E_IX_SCORE_KERNEL {
        128
    } else {
        256
    }
}
/// Max bytes of the `qmask` scratch (`4096 rows x 64 words x 4 B = 1 MiB`).
pub const W6E_QMASK_BYTES: usize = 4 * W6E_MASK_ROWS * W6E_NPW;
/// Max bytes of the `skip` scratch (`64 tiles x 256 B = 16 KiB`).
pub const W6E_SKIP_BYTES: usize = W6E_SKIP_TILES * W6E_SKIP_STRIDE;

/// Checked `qmask` byte size for `alloc_m` chunk rows (`alloc_m * W6E_NPW * 4` B; 4096 rows = 1 MiB).
pub fn qmask_bytes_for(alloc_m: usize) -> Option<usize> {
    alloc_m.checked_mul(W6E_NPW)?.checked_mul(4)
}

/// Checked `skip` byte size for `alloc_m` chunk rows (`ceil(alloc_m / W6E_BQ) * W6E_SKIP_STRIDE` B; 4096 rows = 16 KiB).
pub fn skip_bytes_for(alloc_m: usize) -> Option<usize> {
    alloc_m.div_ceil(W6E_BQ).checked_mul(W6E_SKIP_STRIDE)
}

const _: () = assert!(W6E_MASK_ROWS % W6E_BQ == 0, "chunk mask rows tile exactly");
const _: () = assert!(
    crate::prefill::QSA_PF_SUB == W6E_BQ,
    "one QSA sub-batch = one Q tile (skip tile = sub_off / 64)"
);
const _: () = assert!(W6E_NPW * 32 * 4 == W6E_QSA_MASKED_MAX_KV);

const ENV_PREFILL_PF: &str = "Q38_PREFILL_PF";
const ENV_FUSE: &str = "Q38_FUSE";
const ENV_MEGA: &str = "Q38_MEGA";
const ENV_GDN: &str = "Q38_GDN";

/// Whether a dispatch over chunk rows `[sub_off, sub_off + rows)` at chunk position `pos` takes the masked kernel
/// (its last query sits at `pos + sub_off + rows - 1`, so it attends at most `pos + sub_off + rows` keys).
pub fn eligible(pos: usize, sub_off: usize, rows: usize) -> bool {
    pos.checked_add(sub_off)
        .and_then(|p| p.checked_add(rows))
        .is_some_and(|kv| rows > 0 && kv <= W6E_QSA_MASKED_MAX_KV)
}

/// Leading rows of chunk `[pos, pos + mt)` the whole-chunk masked sparse dispatch serves: `mt` when the whole chunk
/// fits `W6E_QSA_MASKED_MAX_KV`, else the `QSA_PF_SUB`-aligned prefix that does (`0` at / past the limit). Sub-batch
/// `sub_off` lies in the prefix iff `eligible(pos, sub_off, sub_m)`; rows past it keep `k_attn_pf_qsa_g`.
pub fn sparse_eligible_prefix(pos: usize, mt: usize) -> usize {
    let sub = crate::prefill::QSA_PF_SUB;
    match W6E_QSA_MASKED_MAX_KV.checked_sub(pos) {
        Some(room) if mt <= room => mt,
        Some(room) => room / sub * sub,
        None => 0,
    }
}

/// Leading `W6E_BQ`-aligned (`64`-row) 100%-dense prefix inside `[0, n_elig)` for chunk `[pos, pos + mt)`.
/// Every row `r < dense_prefix` satisfies `(pos + r + 1) / 4 <= topk` (exact causal, skipping indexer and
/// `k_qsa_pf_mask_w6e`), while the remaining `[dense_prefix, n_elig)` stays aligned to `W6E_BQ == QSA_PF_SUB`.
pub fn dense_prefix_for(pos: usize, n_elig: usize, topk: usize) -> usize {
    let first_sparse_pos = topk.saturating_mul(4).saturating_add(3);
    let raw_dense = first_sparse_pos.saturating_sub(pos).min(n_elig);
    if raw_dense == n_elig {
        n_elig
    } else {
        (raw_dense / W6E_BQ) * W6E_BQ
    }
}

/// Strict toggle parse (unset / `""` / `"0"` = off, `"1"` = on, anything else `Err`; no trimming).
pub fn parse_toggle(raw: Result<String, std::env::VarError>) -> Result<bool, String> {
    crate::wave2::parse_flag_strict(ENV_W6E_QSA_MASKED, raw)
}

/// Env-only preflight (runs before `METAL_OPEN_LOCK` / `reap_quarantined_devices`). Returns the toggle; with it on,
/// rejects the Wave 3 tile-union prefill, `Q38_PREFILL_PF=0` (env or an off value this process already latched),
/// `Q38_MEGA`, `Q38_FUSE=0`, and a malformed `Q38_BMAX`.
pub fn preflight_env(
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    latched_pf: Option<bool>,
) -> Result<bool, String> {
    if !parse_toggle(get(ENV_W6E_QSA_MASKED))? {
        return Ok(false);
    }
    let e = |why: String| Err(format!("{ENV_W6E_QSA_MASKED}=1 {why}"));
    let w3 = crate::qsa::wave3::Wave3QsaCfg::from_var_lookup(&get)?;
    if w3.pf_union {
        return e(format!(
            "conflicts with {}=1 (mutually exclusive sparse QSA prefill paths)",
            crate::qsa::wave3::ENV_QSA_PF_UNION
        ));
    }
    let off = |k: &str| get(k).as_deref() == Ok("0");
    if latched_pf == Some(false) {
        return e(format!(
            "requires the M2 `*_pf` prefill: this process already latched {ENV_PREFILL_PF}=0; restart it"
        ));
    }
    if off(ENV_PREFILL_PF) {
        return e(format!(
            "requires the M2 `*_pf` prefill: {ENV_PREFILL_PF}=0 would run the legacy per-token attention"
        ));
    }
    if get(ENV_MEGA).is_ok_and(|v| v != "0") {
        return e(format!("conflicts with the {ENV_MEGA} megakernel"));
    }
    if off(ENV_FUSE) {
        return e(format!("requires fused kernels: {ENV_FUSE}=0"));
    }
    let gdn = get(ENV_GDN);
    if gdn.as_deref().is_ok_and(|v| v != "f32r4" && v != "f32r8") {
        return e(format!(
            "needs batched prefill with FP32 GDN state: {ENV_GDN}={gdn:?}"
        ));
    }
    crate::wave2::parse_bmax(get(crate::wave2::ENV_BMAX))
        .map_err(|why| format!("{ENV_W6E_QSA_MASKED}=1 {why}"))?;
    Ok(true)
}

/// Model shape the kernels are written for (`NQ % NKV == 0`, `HD = 256`, partial RoPE 64, `topk >= 1`, `tmax >= 1`).
pub fn validate_shape(
    (qh, kvh, hd, rot): (usize, usize, usize, usize),
    tmax: usize,
    topk: usize,
) -> Result<(), String> {
    if hd != W6E_HD || rot != 64 {
        return Err(format!(
            "needs qsa_hd = {W6E_HD} / qsa_rot = 64 (got {hd} / {rot})"
        ));
    }
    if qh == 0 || kvh == 0 || qh % kvh != 0 {
        return Err(format!(
            "needs qsa_qh % qsa_kvh == 0 with both > 0 (got {qh} / {kvh})"
        ));
    }
    if tmax == 0 || topk == 0 {
        return Err(format!(
            "needs tmax >= 1 and Q38_QSA_TOPK >= 1 (got {tmax} / {topk})"
        ));
    }
    Ok(())
}

/// Validate indexer geometry supported by Wave 6L-1 fused indexer kernels
/// (`idx_nh = 4, idx_kvh = 1, idx_hd = 128, idx_cr = 4`).
pub fn validate_ix_shape(cfg: &crate::model_cfg::ModelCfg) -> Result<(), String> {
    if cfg.idx_nh != 4 || cfg.idx_kvh != 1 || cfg.idx_hd != 128 || cfg.idx_cr != 4 {
        return Err(format!(
            "needs idx_nh = 4 / idx_kvh = 1 / idx_hd = 128 / idx_cr = 4 (got {} / {} / {} / {})",
            cfg.idx_nh, cfg.idx_kvh, cfg.idx_hd, cfg.idx_cr
        ));
    }
    Ok(())
}

/// Every `uint` index the two kernels form, in checked `u128`, at `rows` allocated scratch rows (prefill chunk rows
/// or the `Q38_BMAX` floor, whichever is larger): `proj` / `og` (`nsl`), `kc` / `vc` rows (`(NKV TMAX) x 272` bytes
/// covers the 8-bit KV row stride, the widest format), `sel` (sub-batch-local `QSA_PF_SUB` rows), the chunk-local
/// `qmask` / `skip`, and positions `< tmax + rows`.
pub fn index_bounds(
    (qh, kvh, hd): (usize, usize, usize),
    tmax: usize,
    topk: usize,
    rows: usize,
) -> Result<(), String> {
    let lim = u32::MAX as u128 + 1;
    let (qh, kvh, hd, tmax, topk, rows) = (
        qh as u128,
        kvh as u128,
        hd as u128,
        tmax as u128,
        topk as u128,
        rows as u128,
    );
    let m = |a: Option<u128>, b: u128| a.and_then(|a| a.checked_mul(b));
    let astr =
        m(Some(2 * qh), hd).and_then(|q| m(Some(2 * kvh), hd).and_then(|k| q.checked_add(k)));
    let og_end =
        m(m(Some(qh), hd).map(|q| q.div_ceil(1024)), rows).and_then(|v| v.checked_mul(1024));
    let mask_rows = rows.max(W6E_MASK_ROWS as u128);
    let checks = [
        ("proj", m(astr, rows)),
        ("og (nsl)", og_end),
        ("kc / vc", m(m(Some(kvh), tmax), hd.max(272))),
        ("sel", m(Some(crate::prefill::QSA_PF_SUB as u128), topk)),
        ("qmask", m(Some(mask_rows), W6E_NPW as u128)),
        (
            "skip",
            m(
                Some(mask_rows.div_ceil(W6E_BQ as u128)),
                W6E_SKIP_STRIDE as u128,
            ),
        ),
        ("position", tmax.checked_add(rows)),
    ];
    match checks.iter().find(|(_, end)| end.is_none_or(|e| e > lim)) {
        Some((what, end)) => Err(format!(
            "32-bit MSL index bound exceeded: {what} spans {} elements at {rows} rows (> 2^32)",
            end.map_or("an overflowing number of".into(), |e| e.to_string())
        )),
        None => Ok(()),
    }
}

/// Pure open check: `Ok(None)` when off; with it on the env preflight, model shape and index bounds, returning the
/// raw `Q38_BMAX` (reusing `pre_bmax` when an earlier Wave 6 check already validated it) for `BmaxPinGuard`.
pub fn open_check_at(
    on: bool,
    cfg: &crate::model_cfg::ModelCfg,
    (chunk_m, tail_merge_max): (usize, usize),
    (tmax, topk): (usize, usize),
    get: impl Fn(&str) -> Result<String, std::env::VarError>,
    latched_pf: Option<bool>,
    pre_bmax: Option<usize>,
) -> Result<Option<usize>, String> {
    if !on {
        return Ok(None);
    }
    let e = |why: String| format!("{ENV_W6E_QSA_MASKED}=1 {why}");
    if !preflight_env(&get, latched_pf)? {
        return Err(e(format!(
            "open check: {ENV_W6E_QSA_MASKED} is no longer set to 1"
        )));
    }
    validate_shape(
        (cfg.qsa_qh, cfg.qsa_kvh, cfg.qsa_hd, cfg.qsa_rot),
        tmax,
        topk,
    )
    .and_then(|()| validate_ix_shape(cfg))
    .map_err(|why| e(format!("unsupported model shape: {why}")))?;
    let raw_bmax = match pre_bmax {
        Some(b) => b,
        None => crate::wave2::parse_bmax(get(crate::wave2::ENV_BMAX)).map_err(e)?,
    };
    let alloc_m = crate::wave2::prefill_alloc_rows_for(chunk_m, tail_merge_max, true);
    if alloc_m <= 1 {
        return Err(e(format!(
            "needs batched prefill (chunk rows > 1, got chunk_m={chunk_m} tail_merge_max={tail_merge_max})"
        )));
    }
    if alloc_m > W6E_MAX_M {
        return Err(e(format!(
            "prefill chunk rows {alloc_m} exceed W6E_MAX_M={W6E_MAX_M}"
        )));
    }
    let rows = crate::wave2::w6_moe_alloc_rows(alloc_m, crate::eng::MMAX.max(raw_bmax));
    index_bounds((cfg.qsa_qh, cfg.qsa_kvh, cfg.qsa_hd), tmax, topk, rows).map_err(e)?;
    Ok(Some(raw_bmax))
}

/// Pure loaded-model gate (Astra R1 Major): rejects any condition that would bypass batched prefill (`en.step`),
/// missing attention layers, missing compiled pipelines, or missing/short scratch before `Ready` / lease.
pub fn loaded_gate(
    on: bool,
    batch_unmet: Option<&str>,
    has_attn: bool,
    has_pipelines: bool,
    scratch_ok: bool,
) -> Result<(), String> {
    if !on {
        return Ok(());
    }
    if let Some(why) = batch_unmet {
        return Err(format!(
            "{ENV_W6E_QSA_MASKED}=1 requires batched prefill: {why}"
        ));
    }
    if !has_attn {
        return Err(format!(
            "{ENV_W6E_QSA_MASKED}=1 requires at least one attention layer"
        ));
    }
    if !has_pipelines {
        return Err(format!(
            "{ENV_W6E_QSA_MASKED}=1 missing compiled Wave 6E pipeline"
        ));
    }
    if !scratch_ok {
        return Err(format!(
            "{ENV_W6E_QSA_MASKED}=1 missing or short qmask / skip scratch"
        ));
    }
    Ok(())
}

/// Live batch-prefill guard for `spec_exec::w6_batch_gate` (never silently degrades to token-by-token `en.step`).
pub(crate) fn w6e_batch_gate(on: bool, batch_unmet: Option<&'static str>) -> Result<(), String> {
    loaded_gate(on, batch_unmet, true, true, true)
}

/// Live loaded-model gate for `spec_exec::w6_open_gate` (runs before `Ready` / device lease).
pub(crate) fn w6e_open_gate(
    model: &crate::run::Model,
    batch_unmet: Option<&'static str>,
) -> Result<(), String> {
    let on = model.s.w6e.on;
    let has_attn = model
        .layers
        .iter()
        .any(|l| matches!(l.mix, crate::eng::Mix::Attn { .. }));
    let kb_ok = !crate::eng::kvb_mtp() || model.k.has_pipeline(&format!("{W6E_ATTN_KERNEL}_kb"));
    let has_pipelines = W6E_KERNELS.iter().all(|k| model.k.has_pipeline(k)) && kb_ok;
    let need_rows = model.s.prefill_rows.max(crate::prefill::prefill_m());
    let scratch_ok = (1..=W6E_MAX_M).contains(&need_rows)
        && model.s.w6e.mask_rows >= need_rows
        && qmask_bytes_for(need_rows).is_some_and(|want| {
            model
                .s
                .w6e
                .qmask
                .as_ref()
                .is_some_and(|b| b.length() as usize >= want)
        })
        && skip_bytes_for(need_rows).is_some_and(|want| {
            model
                .s
                .w6e
                .skip
                .as_ref()
                .is_some_and(|b| b.length() as usize >= want)
        });
    loaded_gate(on, batch_unmet, has_attn, has_pipelines, scratch_ok)
}

/// Live [`open_check_at`] for the Metal open (inside `METAL_OPEN_LOCK`, before any q38c global is mutated). `pre` is
/// the raw `Q38_BMAX` earlier Wave 6 checks validated; the result's `bmax_raw` is `pre`, else this check's own
/// validated value when the toggle is on, so `BmaxPinGuard` pins it.
pub(crate) fn w6e_open(
    on: bool,
    cfg: &crate::model_cfg::ModelCfg,
    rows: (usize, usize),
    topk: usize,
    w6: crate::wave2::Wave6aCfg,
    pre: Option<usize>,
) -> erallm_runtime::Result<crate::wave2::Wave6aCfg> {
    let raw = open_check_at(
        on,
        cfg,
        rows,
        (crate::eng::tmax(), topk),
        |k| std::env::var(k),
        crate::prefill::prefill_pf_latched(),
        pre,
    )
    .map_err(erallm_runtime::RuntimeError::Config)?;
    Ok(crate::wave2::Wave6aCfg {
        bmax_raw: pre.or(raw),
        ..w6
    })
}

/// Validate and encode a single Wave 6J-1 mixed dense+sparse dispatch of `k_attn_pf_qsa_masked_w6e` over
/// `[0, rows)` where `[0, dense_rows)` (`dense_rows >= W6E_BQ`, `dense_rows % W6E_BQ == 0`) runs dense
/// (`is_sparse = 0`, zero qmask/skip reads) and `[dense_rows, rows)` runs sparse using chunk-local masks.
/// Panics on any contract violation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_mixed_attn<'a>(
    mut next_enc: impl FnMut(&str) -> &'a metal::ComputeCommandEncoderRef,
    pipe: (&str, Option<&metal::ComputePipelineState>),
    w6e: &crate::eng::W6eScr,
    (proj, xo, ctl): (
        &metal::BufferRef,
        &metal::BufferRef,
        (&metal::BufferRef, u64),
    ),
    ly: &crate::eng::Layer,
    pos: usize,
    mt: usize,
    (rows, dense_rows): (usize, usize),
) {
    let fail = |why: String| -> ! {
        panic!("ADR-0003 Wave 6J-1 QSA mixed attn ({ENV_W6E_QSA_MASKED}=1, pos={pos}, rows={rows}, dense={dense_rows}): {why}; refusing fallback")
    };
    let crate::eng::Mix::Attn { qn, kc, vc, .. } = &ly.mix else {
        unreachable!("encode_mixed_attn: not an attention layer")
    };
    let (ka, pipe_opt) = pipe;
    let Some(ps) = pipe_opt.filter(|_| w6e.on) else {
        fail(format!("toggle off or `{ka}` missing"));
    };
    let (Some(qm), Some(sk)) = (&w6e.qmask, &w6e.skip) else {
        fail("qmask / skip scratch missing".into());
    };
    if dense_rows < W6E_BQ
        || dense_rows >= rows
        || dense_rows % W6E_BQ != 0
        || rows > mt
        || rows > w6e.mask_rows
        || rows > W6E_MASK_ROWS
        || !eligible(pos, 0, rows)
    {
        fail("invalid mixed dense/sparse range or alignment".into());
    }
    let want_qm = qmask_bytes_for(rows).unwrap_or_else(|| fail("qmask overflow".into()));
    let want_sk = skip_bytes_for(rows).unwrap_or_else(|| fail("skip overflow".into()));
    if (qm.length() as usize) < want_qm || (sk.length() as usize) < want_sk {
        fail("qmask / skip scratch short".into());
    }
    let qqh = crate::model_cfg::global_cfg().qsa_qh;
    let e = next_enc(ka);
    e.set_compute_pipeline_state(ps);
    for (i, b, o) in [
        (0, proj, 0u64),
        (1, &*ly.a, *qn),
        (3, kc, 0),
        (4, vc, 0),
        (5, xo, 0),
        (6, ctl.0, ctl.1),
        (8, qm, 0),
        (9, sk, 0),
    ] {
        e.set_buffer(i, Some(b), o);
    }
    let cfg_a = [0u32, mt as u32, rows as u32, dense_rows as u32];
    e.set_bytes(7, 16, cfg_a.as_ptr() as *const _);
    e.dispatch_thread_groups(
        metal::MTLSize::new(rows.div_ceil(W6E_BQ) as u64, qqh as u64, 1),
        metal::MTLSize::new(256, 1, 1),
    );
}

/// Validate and encode the Wave 6L-1 fused QSA indexer over chunk rows `[start_off, end_off)` (`start_off`
/// 64-aligned, `pos + end_off <= W6E_QSA_MASKED_MAX_KV`): batches rows into the largest `W6E_BQ`-aligned
/// packed slice fitting `isc`, runs exact `dot(float4)` + `simd_sum` `k_ix_score_w6e` -> fused radix
/// `k_ix_topk_mask_w6e` -> `k_ix_skip_w6e` directly into chunk-local `qmask` / `skip` (zero `s.isel` round-trip).
/// Fail-fast on any violation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fused_ix<'a>(
    mut next_enc: impl FnMut(&str) -> &'a metal::ComputeCommandEncoderRef,
    pipes: (
        Option<&metal::ComputePipelineState>,
        Option<&metal::ComputePipelineState>,
        Option<&metal::ComputePipelineState>,
    ),
    w6e: &crate::eng::W6eScr,
    (iq, ik, isc, ctl): (
        &metal::BufferRef,
        &metal::BufferRef,
        &metal::BufferRef,
        (&metal::BufferRef, u64),
    ),
    pos: usize,
    (start_off, end_off): (usize, usize),
) {
    let fail = |why: String| -> ! {
        panic!(
            "ADR-0003 Wave 6L-1 fused QSA indexer ({ENV_W6E_QSA_MASKED}=1, pos={pos}, rows={start_off}..{end_off}): {why}; refusing fallback"
        )
    };
    if !w6e.on {
        fail(format!("{ENV_W6E_QSA_MASKED} is off"));
    }
    let (Some(sc_ps), Some(tk_ps), Some(sk_ps)) = pipes else {
        fail("fused indexer pipeline missing".into());
    };
    let (Some(qm), Some(sk)) = (&w6e.qmask, &w6e.skip) else {
        fail("qmask / skip scratch missing".into());
    };
    if start_off >= end_off
        || start_off % W6E_BQ != 0
        || end_off > w6e.mask_rows
        || end_off > W6E_MASK_ROWS
        || !eligible(pos, start_off, end_off - start_off)
    {
        fail("invalid fused indexer range or alignment".into());
    }
    let want_qm = qmask_bytes_for(end_off).unwrap_or_else(|| fail("qmask overflow".into()));
    let want_sk = skip_bytes_for(end_off).unwrap_or_else(|| fail("skip overflow".into()));
    if (qm.length() as usize) < want_qm || (sk.length() as usize) < want_sk {
        fail("qmask / skip scratch short".into());
    }
    let ixq = crate::model_cfg::global_cfg().idx_q_dim();
    let isc_floats = (isc.length() as usize) / 4;
    let mut sub_off = start_off;
    while sub_off < end_off {
        let mut sub_m = W6E_BQ.min(end_off - sub_off);
        while sub_off + sub_m < end_off {
            let cand_m = (sub_m + W6E_BQ).min(end_off - sub_off);
            let cand_cnt = (pos + sub_off + cand_m) / 4;
            if cand_m
                .checked_mul(cand_cnt.max(1))
                .is_some_and(|n| n <= isc_floats)
            {
                sub_m = cand_m;
            } else {
                break;
            }
        }
        let cnt_max = (pos + sub_off + sub_m) / 4;
        let sc_stride = cnt_max.max(1);
        if !sub_m
            .checked_mul(sc_stride)
            .is_some_and(|n| n <= isc_floats)
        {
            fail(format!(
                "s.isc short ({isc_floats} floats < {sub_m} * {sc_stride})"
            ));
        }
        if cnt_max > 0 {
            let e = next_enc(W6E_IX_SCORE_KERNEL);
            e.set_compute_pipeline_state(sc_ps);
            e.set_buffer(0, Some(iq), (4 * ixq * sub_off) as u64);
            e.set_buffer(1, Some(ik), 0);
            e.set_buffer(2, Some(isc), 0);
            e.set_buffer(3, Some(ctl.0), ctl.1);
            let cfg_s = [sub_off as u32, sub_m as u32, sc_stride as u32, 0u32];
            e.set_bytes(4, 16, cfg_s.as_ptr() as *const _);
            e.dispatch_thread_groups(
                metal::MTLSize::new(cnt_max.div_ceil(16) as u64, sub_m.div_ceil(32) as u64, 1),
                metal::MTLSize::new(128, 1, 1),
            );
        }
        {
            let e = next_enc(W6E_IX_TOPK_MASK_KERNEL);
            e.set_compute_pipeline_state(tk_ps);
            e.set_buffer(0, Some(isc), 0);
            e.set_buffer(1, Some(qm), 0);
            e.set_buffer(2, Some(ctl.0), ctl.1);
            let cfg_t = [
                sub_off as u32,
                sub_m as u32,
                sc_stride as u32,
                sub_off as u32,
            ];
            e.set_bytes(3, 16, cfg_t.as_ptr() as *const _);
            e.dispatch_thread_groups(
                metal::MTLSize::new(sub_m as u64, 1, 1),
                metal::MTLSize::new(256, 1, 1),
            );
        }
        {
            let e = next_enc(W6E_IX_SKIP_KERNEL);
            e.set_compute_pipeline_state(sk_ps);
            e.set_buffer(0, Some(qm), 0);
            e.set_buffer(1, Some(sk), 0);
            e.set_buffer(2, Some(ctl.0), ctl.1);
            let cfg_k = [sub_off as u32, sub_m as u32, sub_off as u32, 0u32];
            e.set_bytes(3, 16, cfg_k.as_ptr() as *const _);
            e.dispatch_thread_groups(
                metal::MTLSize::new(sub_m.div_ceil(W6E_BQ) as u64, 1, 1),
                metal::MTLSize::new(256, 1, 1),
            );
        }
        sub_off += sub_m;
    }
}

#[cfg(all(test, target_os = "macos"))]
#[path = "wave6e_tests_gpu.rs"]
mod tests_gpu;
