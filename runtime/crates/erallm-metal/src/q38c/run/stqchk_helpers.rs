use super::*;

/// Default STQ hidden-state reference dump (`ERALLM_TEST_ASSETS/stqchk/sushi_hidden_kv16`).
pub(super) fn default_stqchk_hidden_dir() -> String {
    crate::test_assets::path("stqchk/sushi_hidden_kv16")
}
/// Default STQ baseline reference dump (`ERALLM_TEST_ASSETS/stqchk/sushi_fix_kv16`).
pub(super) fn default_stqchk_baseline_dir() -> String {
    crate::test_assets::path("stqchk/sushi_fix_kv16")
}

/// NaN/Inf-rejecting maximum: never silently drops NaN like `f64::max`.
pub(crate) fn checked_max(a: f64, b: f64, label: &str) -> Result<f64, String> {
    if !a.is_finite() || !b.is_finite() {
        return Err(format!("{label}: non-finite metric ({a}, {b})"));
    }
    Ok(if a >= b { a } else { b })
}

/// NaN/Inf-rejecting max-abs relative error: asserts every GPU output element, every reference element,
/// and the final error metric are strictly finite.
pub(crate) fn checked_rel_err(got: &[f32], want: &[f64], label: &str) -> Result<f64, String> {
    if got.is_empty() || got.len() != want.len() {
        return Err(format!(
            "{label}: length mismatch got={} want={}",
            got.len(),
            want.len()
        ));
    }
    let mut me = 0.0f64;
    let mut mx = 1e-12f64;
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        if !a.is_finite() {
            return Err(format!("{label}: non-finite GPU output {a} at index {i}"));
        }
        if !b.is_finite() {
            return Err(format!("{label}: non-finite reference {b} at index {i}"));
        }
        me = checked_max(me, (a as f64 - b).abs(), label)?;
        mx = checked_max(mx, b.abs(), label)?;
    }
    let err = me / mx;
    if !err.is_finite() {
        return Err(format!("{label}: non-finite relative error {err}"));
    }
    Ok(err)
}

/// NaN/Inf-rejecting cosine similarity in f64 between two f32 slices.
pub(crate) fn checked_cosine(got: &[f32], want: &[f32], label: &str) -> Result<f64, String> {
    if got.is_empty() || got.len() != want.len() {
        return Err(format!(
            "{label}: length mismatch got={} want={}",
            got.len(),
            want.len()
        ));
    }
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        if !a.is_finite() {
            return Err(format!("{label}: non-finite GPU output {a} at index {i}"));
        }
        if !b.is_finite() {
            return Err(format!("{label}: non-finite reference {b} at index {i}"));
        }
        let (af, bf) = (a as f64, b as f64);
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    if na <= 0.0 || nb <= 0.0 {
        return Err(format!(
            "{label}: zero-norm vector (na={na:.3e}, nb={nb:.3e})"
        ));
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    if !cos.is_finite() {
        return Err(format!("{label}: non-finite cosine {cos}"));
    }
    Ok(cos)
}

#[derive(Clone, Debug)]
pub(super) struct StqBaselinePrompt {
    pub(super) id: String,
    pub(super) prompt_tokens: Vec<u32>,
    pub(super) generated_tokens: Vec<u32>,
}

pub(super) fn parse_csv_u32(path: &std::path::Path) -> Result<Vec<u32>, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut out = Vec::new();
    for tok in txt.trim().split(',').filter(|s| !s.trim().is_empty()) {
        let v: u32 = tok
            .trim()
            .parse()
            .map_err(|e| format!("parse {} tok '{tok}': {e}", path.display()))?;
        crate::ple::validate_token(v, V, &path.display().to_string())?;
        out.push(v);
    }
    Ok(out)
}

pub(super) fn load_stq_baseline_prompts(
    baseline_dir: &std::path::Path,
) -> Result<Vec<StqBaselinePrompt>, String> {
    let bp = baseline_dir.join("baseline.json");
    let raw = std::fs::read(&bp).map_err(|e| format!("read {}: {e}", bp.display()))?;
    let v: serde_json::Value =
        serde_json::from_slice(&raw).map_err(|e| format!("parse {}: {e}", bp.display()))?;
    let arr = v["prompts"]
        .as_array()
        .ok_or_else(|| format!("{}: missing prompts array", bp.display()))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let id = item["id"]
            .as_str()
            .ok_or_else(|| format!("{}: prompt missing id", bp.display()))?
            .to_string();
        let rel_dir = item["dir"]
            .as_str()
            .ok_or_else(|| format!("{}: prompt {id} missing dir", bp.display()))?;
        let pdir = baseline_dir.join(rel_dir);
        let prompt_tokens = parse_csv_u32(&pdir.join("prompt_tokens.txt"))?;
        let generated_tokens = parse_csv_u32(&pdir.join("generated_tokens.txt"))?;
        out.push(StqBaselinePrompt {
            id,
            prompt_tokens,
            generated_tokens,
        });
    }
    if out.is_empty() {
        return Err(format!("{}: empty prompts list", bp.display()));
    }
    Ok(out)
}

/// Read token `tok_idx`'s BF16 hidden boundary vector (`len` elements = `H` for `boundary-00..48.bin`) as f32.
pub(super) fn read_bf16_boundary_row(
    path: &std::path::Path,
    tok_idx: usize,
    len: usize,
) -> Result<Vec<f32>, String> {
    use std::os::unix::fs::FileExt;
    let f = std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let flen = f
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len();
    let row_bytes = (len * 2) as u64;
    let off = (tok_idx as u64)
        .checked_mul(row_bytes)
        .ok_or_else(|| format!("{}: offset overflow", path.display()))?;
    let end = off
        .checked_add(row_bytes)
        .ok_or_else(|| format!("{}: end offset overflow", path.display()))?;
    if end > flen {
        return Err(format!(
            "{}: token {tok_idx} slice [{off}..{end}] exceeds file length {flen}",
            path.display(),
        ));
    }
    let mut raw = vec![0u8; len * 2];
    f.read_exact_at(&mut raw, off)
        .map_err(|e| format!("pread {}@{off}: {e}", path.display()))?;
    Ok(raw
        .chunks_exact(2)
        .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
        .collect())
}

pub(super) const STQCHK_MIN_COS_FLOOR: f64 = 0.999;

pub(super) fn validate_stqchk_cos_thr(raw: Option<&str>) -> Result<f64, String> {
    match raw {
        None => Ok(STQCHK_MIN_COS_FLOOR),
        Some(s) => {
            let v: f64 = s
                .parse()
                .map_err(|e| format!("invalid Q38_STQCHK_COS_THR '{s}': {e}"))?;
            if !v.is_finite() || v < STQCHK_MIN_COS_FLOOR || v > 1.0 {
                return Err(format!(
                    "Q38_STQCHK_COS_THR {v} must be in [{STQCHK_MIN_COS_FLOOR}, 1.0]"
                ));
            }
            Ok(v)
        }
    }
}

#[cfg(test)]
pub(super) fn require_stqchk_full_fixtures(
    hid_dir: &std::path::Path,
    base_dir: &std::path::Path,
    tmax: usize,
    toks_cap: usize,
    gen_override: Option<usize>,
) -> Result<(StqBaselinePrompt, Vec<(StqBaselinePrompt, usize)>), String> {
    require_stqchk_full_fixtures_nl(hid_dir, base_dir, tmax, toks_cap, gen_override, 48)
}

pub(super) fn require_stqchk_full_fixtures_nl(
    hid_dir: &std::path::Path,
    base_dir: &std::path::Path,
    tmax: usize,
    toks_cap: usize,
    gen_override: Option<usize>,
    nl: usize,
) -> Result<(StqBaselinePrompt, Vec<(StqBaselinePrompt, usize)>), String> {
    let v = crate::model_cfg::global_cfg().vocab;
    for li in 0..=nl {
        let bp = hid_dir.join(format!("boundary-{li:02}.bin"));
        if !bp.is_file() {
            return Err(format!(
                "stqchk --full missing required boundary fixture: {}",
                bp.display()
            ));
        }
    }
    let prompts = load_stq_baseline_prompts(base_dir)?;
    let find_named = |want_id: &str, want_plen: usize| -> Result<StqBaselinePrompt, String> {
        let bp = prompts
            .iter()
            .find(|p| p.id == want_id)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "stqchk --full missing required named fixture '{want_id}' in {}",
                    base_dir.display()
                )
            })?;
        if bp.prompt_tokens.len() != want_plen {
            return Err(format!(
                "stqchk --full fixture '{want_id}' prompt_tokens len {} != expected {want_plen}",
                bp.prompt_tokens.len()
            ));
        }
        if bp.generated_tokens.len() < 32 {
            return Err(format!(
                "stqchk --full fixture '{want_id}' generated_tokens len {} < 32",
                bp.generated_tokens.len()
            ));
        }
        crate::ple::validate_tokens(
            &bp.prompt_tokens,
            v,
            &format!("stqchk --full fixture {want_id}"),
        )?;
        Ok(bp)
    };
    let p64 = find_named("p64", 64)?;
    let p256 = find_named("p256", 256)?;
    let mut plan = Vec::with_capacity(2);
    for bp in [p64.clone(), p256] {
        let gen_len = gen_override.unwrap_or_else(|| bp.generated_tokens.len().clamp(8, 32));
        if gen_len == 0 {
            return Err(format!(
                "stqchk --full fixture '{}': gen_len must be >= 1",
                bp.id
            ));
        }
        // Validate prompt + decode/MTP worst-case slot span BEFORE any GPU buffer copy.
        let max_need = bp
            .prompt_tokens
            .len()
            .checked_add(gen_len)
            .and_then(|v| v.checked_add(16))
            .ok_or_else(|| format!("stqchk --full fixture '{}': length overflow", bp.id))?;
        if bp.prompt_tokens.len() + gen_len > tmax || max_need > toks_cap {
            return Err(format!(
                "stqchk --full fixture '{}': prompt({}) + gen({}) exceeds tmax({}) or toks_cap({})",
                bp.id,
                bp.prompt_tokens.len(),
                gen_len,
                tmax,
                toks_cap
            ));
        }
        plan.push((bp, gen_len));
    }
    Ok((p64, plan))
}

pub(super) fn verify_mtp_full_greedy_coverage(
    id: &str,
    plen: usize,
    gen_len: usize,
    plain_toks: &[u32],
    mtp_toks: &[u32],
    kept: &[u32],
    eos_ids: &[u32],
) -> Result<usize, String> {
    if plain_toks.len() <= plen {
        return Err(format!(
            "stqchk --full {id}: plain produced 0 tokens (len={} <= plen={plen})",
            plain_toks.len()
        ));
    }
    let plain_eos = eng::first_eos(plain_toks, plen, eos_ids);
    let mtp_eos = eng::first_eos(mtp_toks, plen, eos_ids);
    match plain_eos {
        Some(e) => {
            let expected_len = e + 1;
            if plain_toks.len() != expected_len {
                return Err(format!(
                    "stqchk --full {id}: plain len {} != EOS end {expected_len}",
                    plain_toks.len()
                ));
            }
            if mtp_eos != Some(e) || mtp_toks.len() != expected_len {
                return Err(format!(
                    "stqchk --full {id}: MTP EOS mismatch (plain eos={e} len={expected_len}, mtp eos={mtp_eos:?} len={})",
                    mtp_toks.len()
                ));
            }
        }
        None => {
            let expected_len = plen + gen_len;
            if plain_toks.len() != expected_len {
                return Err(format!(
                    "stqchk --full {id}: plain generated {} tokens != requested {gen_len} (no EOS)",
                    plain_toks.len().saturating_sub(plen)
                ));
            }
            if mtp_eos.is_some() {
                return Err(format!("stqchk --full {id}: MTP hit spurious EOS at {mtp_eos:?} while plain had no EOS"));
            }
            if mtp_toks.len() < expected_len {
                return Err(format!(
                    "stqchk --full {id}: MTP truncated early (len={} < required {expected_len})",
                    mtp_toks.len()
                ));
            }
        }
    }
    let req_len = plain_toks.len();
    if plain_toks[..req_len] != mtp_toks[..req_len] {
        let matched = (plen..req_len)
            .filter(|&i| plain_toks[i] == mtp_toks[i])
            .count();
        return Err(format!(
            "stqchk --full {id}: MTP != plain greedy ({matched}/{} matched)",
            req_len - plen
        ));
    }
    if kept.is_empty() || !kept.iter().all(|&k| k >= 1) {
        return Err(format!(
            "stqchk --full {id}: invalid MTP kept counts {kept:?}"
        ));
    }
    Ok(req_len - plen)
}

/// Gate-0 STQ verification suite (wired in PR-1; execute ONLY after PR-2 M4 GPU approval):
///   1. Exhaustive 0-ULP `k_decall_w15_n{32,42,48,52,56,64,72,80,96}` (32768 x 2 codewords) vs `stq::trellis_lut`.
///   2. Single-layer dense STQ-K6 MMA (`M=1,3,6,32`) & K-sliced `out_proj`/`o_proj` (`M=1,3,6,32`) vs
///      `stq::project_f64_kernel_ref` (FP16 `x_prep` + FP64 reference inner/H128/scaling bounding GPU FP32 rounding
///      within `< 5e-4`; `stq::project_f64(..., true)` is reserved for `stqref.py` cross-checks). Every output element
///      and error metric must be strictly finite.
///   3. Single-layer ragged MoE (`k_stq_moe_plan` + `k_stq_egu_rag` + `k_stq_edn_rag`, `c=1` and `c=2`) vs
///      `stq::project_f64_kernel_ref`, asserting finiteness across all 20 active slots.
///   4. Affine 8-bit `gs=128` (`k_a8_g128` / `k_a8_g128_m`) across `M in {1, 2, 3, 6}` vs CPU f64.
///   5. Optional `--full` (`Q38_STQCHK_FULL=1`): mandatory 48L boundary cosine (`boundary-00..=48.bin`, optional `49`,
///      `cos >= 0.999` floor) + mandatory named `p64` and `p256` fixtures validated before buffer copies + full
///      `MTP == plain greedy` coverage of every requested token through EOS.
pub(super) static STQCHK_DIAG_FAIL: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
/// Q38_STQCHK_DIAG=1 (diagnostic only): print every --full boundary cosine; cosine failures are deferred to the end
pub(super) fn stqchk_diag() -> bool {
    std::env::var("Q38_STQCHK_DIAG").is_ok_and(|v| v != "0")
}
pub(super) fn stqchk_cos_check(ok: bool, msg: &str) {
    if stqchk_diag() {
        println!("stqchk-diag {msg} {}", if ok { "ok" } else { "BELOW" });
        if !ok {
            STQCHK_DIAG_FAIL.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        return;
    }
    assert!(ok, "{msg}");
}
