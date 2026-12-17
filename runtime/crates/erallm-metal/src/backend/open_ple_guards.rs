//! Cross-platform 0-GPU overlay selector, mix-store file/signs, legacy 4-bit PLE header,
//! and checkpoint PLE row-coverage guards for `erallm-metal`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use erallm_runtime::{Result, RuntimeError};

/// Parsed & preflight-validated `Q38_MOE_MIX` + `Q38_MIX_DIRS` plan (R4 M3 / R5 M1).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParsedMoeMix {
    pub layers: Vec<(usize, usize)>,
    pub dirs: BTreeMap<usize, PathBuf>,
}

/// Complete preflight overlay plan matching `q38c::eng::Loader::new` (`Q38_DENSE4`,
/// `Q38_MOE_MIX` xor `Q38_DENSE3`, active `[e8p, e8p4, e8p5, s4d]` flags, plus selectors).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OverlayPlan {
    pub dense4_dir: Option<PathBuf>,
    pub dense3_dir: Option<PathBuf>,
    pub moe_mix: Option<ParsedMoeMix>,
    pub expert_f3_flags: [bool; 4],
}

/// Check whether `dir` contains any file whose name ends with `suffix` (matches `f3_cfg.rs`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn dir_contains_suffix(dir: &str, suffix: &str) -> bool {
    std::fs::read_dir(dir)
        .map(|r| {
            r.flatten()
                .any(|f| f.file_name().to_string_lossy().ends_with(suffix))
        })
        .unwrap_or(false)
}

/// Exact mirror of `q38c::moe_frt::{e8p_on, e8p4_on, e8p5_on, s4d_on}`, scanning BOTH
/// `Q38_DENSE3` and `Q38_MOE3_REAL` when the explicit override env var is unset.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn detect_expert_f3_flags<F, D>(get_env: &F, dir_has_suffix: &D) -> [bool; 4]
where
    F: Fn(&str) -> Option<String>,
    D: Fn(&str, &str) -> bool,
{
    const SPECS: [(&str, &str); 4] = [
        ("Q38_E8P", "_e8p.safetensors"),
        ("Q38_E8P4", "_e8p4.safetensors"),
        ("Q38_E8P5", "_e8p5.safetensors"),
        ("Q38_S4D", "_s4d14.safetensors"),
    ];
    let mut flags = [false; 4];
    for (idx, &(env_key, suffix)) in SPECS.iter().enumerate() {
        flags[idx] = match get_env(env_key) {
            Some(v) => v != "0",
            None => ["Q38_DENSE3", "Q38_MOE3_REAL"]
                .iter()
                .filter_map(|k| get_env(k))
                .any(|d| dir_has_suffix(&d, suffix)),
        };
    }
    flags
}

/// Validate `Q38_OV_LAYERS` / `Q38_E8P_CFG` using exact `q38c::eng::ov_layer_ok` precedence
/// (`Q38_OV_LAYERS` wins over `Q38_E8P_CFG`; otherwise `Q38_E8P_CFG` must be `"57G"` or `"52G"`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn validate_overlay_selectors<F>(get_env: &F) -> Result<()>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(r) = get_env("Q38_OV_LAYERS") {
        let valid = match r.split_once('-') {
            Some((a, b)) => a.parse::<usize>().is_ok() && b.parse::<usize>().is_ok(),
            None => r.parse::<usize>().is_ok(),
        };
        if !valid {
            return Err(RuntimeError::Config(format!(
                "invalid Q38_OV_LAYERS='{r}': expected '<layer>' or '<start>-<end>' usize"
            )));
        }
        return Ok(());
    }
    if let Some(c) = get_env("Q38_E8P_CFG") {
        if c != "57G" && c != "52G" {
            return Err(RuntimeError::Config(format!(
                "invalid Q38_E8P_CFG='{c}': expected '57G' or '52G'"
            )));
        }
    }
    Ok(())
}

/// Reject unsupported legacy research PLE env overrides (`Q38_NGL`, `Q38_PLE_SLACKTIER != 0`)
/// whose backing uses unchecked raw-pointer indexing (`q38c::ngl::Ngl::row_ptr`) (R13-B1).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn validate_ple_backend_env<F>(get_env: &F) -> Result<()>
where
    F: Fn(&str) -> Option<String>,
{
    if get_env("Q38_NGL").is_some() {
        return Err(RuntimeError::Config(
            "Q38_NGL legacy research PLE backend is unsupported by MetalStepDevice; use the manifest-declared Q4PLES1 table".into(),
        ));
    }
    if get_env("Q38_PLE_SLACKTIER").is_some_and(|v| v != "0") {
        return Err(RuntimeError::Config(
            "Q38_PLE_SLACKTIER legacy research PLE backend is unsupported by MetalStepDevice; use the manifest-declared Q4PLES1 table".into(),
        ));
    }
    Ok(())
}

/// Validate `Q38_LOAD_THREADS` matching `q38c::run::load_model` (`usize >= 1` when set).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn validate_load_threads_env<F>(get_env: &F) -> Result<()>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(raw) = get_env("Q38_LOAD_THREADS") {
        let n = raw.parse::<usize>().map_err(|_| {
            RuntimeError::Config(format!(
                "invalid Q38_LOAD_THREADS='{raw}': expected positive integer"
            ))
        })?;
        if n == 0 {
            return Err(RuntimeError::Config(
                "invalid Q38_LOAD_THREADS=0: expected >= 1".into(),
            ));
        }
    }
    Ok(())
}

/// Validate `Q38_TMAX` matching `q38c::eng::tmax` (`>= 4096` and multiple of `64` when set).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn validate_tmax_env<F>(get_env: &F) -> Result<()>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(raw) = get_env("Q38_TMAX") {
        let t = raw.parse::<usize>().map_err(|_| {
            RuntimeError::Config(format!(
                "invalid Q38_TMAX='{raw}': expected integer >= 4096, multiple of 64"
            ))
        })?;
        if t < 4096 || t % 64 != 0 {
            return Err(RuntimeError::Config(format!(
                "invalid Q38_TMAX={t}: expected >= 4096 and multiple of 64"
            )));
        }
    }
    Ok(())
}

/// Validate `Q38_S4D_AS` matching `q38c::moe_frt::s4d_fmt` (`"tg"` or `"const"` when set).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn validate_s4d_as_env<F>(get_env: &F) -> Result<()>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(v) = get_env("Q38_S4D_AS") {
        if v != "tg" && v != "const" {
            return Err(RuntimeError::Config(format!(
                "invalid Q38_S4D_AS='{v}': expected 'tg' or 'const'"
            )));
        }
    }
    Ok(())
}

/// Exact layer file path matching `q38c::moe_frt::mix_file`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn mix_file_for(dir: &Path, layer: usize, planes: usize) -> PathBuf {
    let tag = match planes {
        3 => "e8p",
        4 => "e8p4",
        14 => "s4d14",
        _ => "e8p5",
    };
    dir.join(format!("layer_{layer:02}_{tag}.safetensors"))
}

/// Exact tensor-keep filter matching `q38c::moe_frt::mix_store` (`signs.safetensors` keeps all).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn mix_keep_tensor(
    file: &Path,
    key: &str,
    layers: &[(usize, usize)],
    lut0: Option<&Path>,
) -> bool {
    let Some(name) = file.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if name == "signs.safetensors" {
        return true;
    }
    let Some(p) = (match name.rsplit('_').next() {
        Some("e8p.safetensors") => Some(3usize),
        Some("e8p4.safetensors") => Some(4),
        Some("e8p5.safetensors") => Some(5),
        Some("s4d14.safetensors") => Some(14),
        _ => None,
    }) else {
        return false;
    };
    if key.starts_with("__lut_s4d14") {
        return lut0 == Some(file);
    }
    let Some(rest) = name.strip_prefix("layer_") else {
        return false;
    };
    let Some(l) = rest.get(..2).and_then(|s| s.parse::<usize>().ok()) else {
        return false;
    };
    let Some(&(g, d)) = layers.get(l) else {
        return false;
    };
    if key.contains("switch_mlp.gate_proj.") || key.contains("switch_mlp.up_proj.") {
        p == g
    } else if key.contains("switch_mlp.down_proj.") {
        p == d
    } else {
        false
    }
}

/// Verify every selected mix layer file exists and every plane directory has byte-identical
/// `signs.safetensors`, returning `(d0, files, lut0)` for `Store::try_open_filtered`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn verify_mix_signs_and_files(
    mix: &ParsedMoeMix,
) -> Result<(PathBuf, Vec<PathBuf>, Option<PathBuf>)> {
    let d0 = mix
        .dirs
        .values()
        .next()
        .ok_or_else(|| RuntimeError::Config("Q38_MIX_DIRS has no directories".into()))?
        .clone();
    let mut files = Vec::new();
    for (l, &(g, d)) in mix.layers.iter().enumerate() {
        for p in [g, d] {
            let dir = mix.dirs.get(&p).ok_or_else(|| {
                RuntimeError::Config(format!("Q38_MIX_DIRS: missing directory for {p}-plane"))
            })?;
            let f = mix_file_for(dir, l, p);
            if !f.is_file() {
                return Err(RuntimeError::Format(format!(
                    "Q38_MOE_MIX: missing layer file {}",
                    f.display()
                )));
            }
            if !files.contains(&f) {
                files.push(f);
            }
        }
    }
    let sg0 = d0.join("signs.safetensors");
    let sg0_bytes = std::fs::read(&sg0)
        .map_err(|e| RuntimeError::Format(format!("Q38_MIX_DIRS: read {}: {e}", sg0.display())))?;
    for d in mix.dirs.values() {
        let sg = d.join("signs.safetensors");
        let bytes = std::fs::read(&sg).map_err(|e| {
            RuntimeError::Format(format!("Q38_MIX_DIRS: read {}: {e}", sg.display()))
        })?;
        if bytes != sg0_bytes {
            return Err(RuntimeError::Format(format!(
                "Q38_MIX_DIRS: {} signs.safetensors differs from {}",
                sg.display(),
                sg0.display()
            )));
        }
    }
    let lut0 = files
        .iter()
        .find(|f| f.to_string_lossy().ends_with("_s4d14.safetensors"))
        .cloned();
    files.push(sg0);
    Ok((d0, files, lut0))
}

/// Validate that every head's reachable PLE row interval `[off, off + size)` fits `0..table_rows`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn validate_ple_row_coverage(
    sizes: &[i64],
    offs: &[i64],
    table_rows: usize,
    label: &str,
) -> Result<()> {
    use erallm_assets::ple::{validate_ple_row_intervals_checked, PleRowIntervalError};
    validate_ple_row_intervals_checked(sizes, offs, table_rows).map_err(|err| {
        RuntimeError::Format(match err {
            PleRowIntervalError::HeadCountMismatch {
                sizes_len,
                offsets_len,
            } => format!(
                "PLE {label}: expected 16 head sizes/offsets (got {sizes_len}, {offsets_len})"
            ),
            PleRowIntervalError::EmptyTable => format!("PLE {label}: table has 0 rows"),
            PleRowIntervalError::InvalidInterval { head, size, offset } => {
                format!("PLE {label}: head {head} invalid interval (size={size}, offset={offset})")
            }
            PleRowIntervalError::OutOfBounds {
                head,
                offset,
                end,
                total_rows,
            } => format!(
                "PLE {label}: head {head} reachable rows [{offset}..{end}) exceed table_rows={total_rows}"
            ),
            PleRowIntervalError::RowIndexOverflow { head, size, offset } => format!(
                "PLE {label}: head {head} reachable row index overflows i64 (size={size}, offset={offset})"
            ),
        })
    })
}

/// Preflight-verified PLE metadata snapshot reconciled against live `model.ng` after load (R11-M1).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VerifiedPleMetadata {
    pub mult: [i64; 3],
    pub sizes: [i64; 16],
    pub offs: [i64; 16],
    pub eos: u32,
    pub ple_hdim: usize,
    pub vocab: usize,
    pub table_rows: usize,
}

/// Reconcile the PLE multipliers, head sizes/offsets, EOS, head dim, vocab, exact TRELLIS row
/// count, and reachable row intervals installed in `model.ng` against the preflight snapshot,
/// returning the 16 per-head max reachable rows (`offs[j] + sizes[j] - 1`) for live backing probe.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn validate_loaded_ple_runtime(
    expected: &VerifiedPleMetadata,
    actual_mult: &[i64; 3],
    actual_sizes: &[i64; 16],
    actual_offs: &[i64; 16],
    actual_eos: u32,
    actual_ple_hdim: usize,
    actual_vocab: usize,
    actual_table_rows: Option<usize>,
) -> Result<[i64; 16]> {
    if let Some(rows) = actual_table_rows {
        if rows != expected.table_rows {
            return Err(RuntimeError::Config(format!(
                "loaded TRELLIS PLE table_rows {rows} != preflight {}",
                expected.table_rows
            )));
        }
    }
    let rows = actual_table_rows.unwrap_or(expected.table_rows);
    validate_ple_row_coverage(actual_sizes, actual_offs, rows, "loaded model.ng")?;
    if actual_mult != &expected.mult
        || actual_sizes != &expected.sizes
        || actual_offs != &expected.offs
        || actual_eos != expected.eos
        || actual_ple_hdim != expected.ple_hdim
        || actual_vocab != expected.vocab
    {
        return Err(RuntimeError::Config(
            "loaded model.ng PLE metadata differs from preflight-validated checkpoint config"
                .into(),
        ));
    }
    let mut max_rows = [0i64; 16];
    for (j, slot) in max_rows.iter_mut().enumerate() {
        *slot = expected.offs[j] + (expected.sizes[j] - 1);
    }
    Ok(max_rows)
}

/// Probe the live loaded `model.ng` backing (`TRELLIS` or `BF16` ONLY; rejects legacy 4-bit/NGL/
/// SlackTier BEFORE any gather so `Ngl::row_ptr` unchecked indexing and whole-mmap legacy reads
/// are unreachable, R13-B1/R13-M1) at min (`offs`), max (`offs + sizes - 1`), and last snapshot
/// row (`expected_table_rows - 1`).
#[cfg(target_os = "macos")]
pub(crate) fn probe_loaded_ngram_bounds(
    ng: &crate::ple::Ngram,
    min_rows: &[i64; 16],
    max_rows: &[i64; 16],
    expected_table_rows: usize,
) -> Result<()> {
    if expected_table_rows == 0 {
        return Err(RuntimeError::Config(
            "PLE expected_table_rows must be > 0".into(),
        ));
    }
    let last_snapshot_rows = [(expected_table_rows - 1) as i64; 16];
    let mut probe_buf = vec![0u8; ng.slot_bytes()];
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ng.gather(min_rows, &mut probe_buf);
        ng.gather(max_rows, &mut probe_buf);
        ng.gather(&last_snapshot_rows, &mut probe_buf);
    }))
    .map_err(|_| {
        RuntimeError::Config(
            "loaded PLE table backing failed min/max/snapshot reachable-row coverage probe".into(),
        )
    })
}

/// Validate checkpoint PLE JSON parameters and i64 metadata tensors against `table_rows`
/// across all three PLE formats (`Q4PLES1`, `BF16`, legacy 4-bit) before locking process globals.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn validate_ple_config_and_coverage<F>(
    raw_json: &serde_json::Value,
    vocab: usize,
    ple_hdim: usize,
    table_rows: usize,
    label: &str,
    read_i64_tensor: F,
) -> Result<VerifiedPleMetadata>
where
    F: Fn(&str, usize) -> Result<Vec<i64>>,
{
    let cfg = raw_json.get("text_config").unwrap_or(raw_json);
    let first_ple_id = cfg
        .get("ple_layer_ids")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .and_then(|v| v.as_u64())
        .filter(|&id| id >= 1)
        .ok_or_else(|| {
            RuntimeError::Format(format!("PLE {label}: missing valid ple_layer_ids[0] >= 1"))
        })?;
    if cfg.get("ngram_size").and_then(|v| v.as_u64())
        != Some(erallm_assets::ple::PLE_NGRAM_SIZE as u64)
        || cfg.get("heads_per_ngram").and_then(|v| v.as_u64())
            != Some(erallm_assets::ple::PLE_HEADS_PER_NGRAM as u64)
    {
        return Err(RuntimeError::Format(format!(
            "PLE {label}: expected ngram_size={} and heads_per_ngram={}",
            erallm_assets::ple::PLE_NGRAM_SIZE,
            erallm_assets::ple::PLE_HEADS_PER_NGRAM
        )));
    }
    // Canonical value resolved by `erallm_runtime::checkpoint::resolve_ple_eos_token_id`.
    let eos = cfg
        .get("ple_eos_token_id")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| {
            RuntimeError::Format(format!("PLE {label}: missing integer ple_eos_token_id"))
        })?;
    if eos >= vocab as u64 {
        return Err(RuntimeError::Format(format!(
            "PLE {label}: ple_eos_token_id {eos} >= vocab {vocab}"
        )));
    }
    let layer_idx = (first_ple_id - 1) as usize;
    let pfx = format!("language_model.model.layers.{layer_idx}.ple.ple_embedding");
    let mult_v = read_i64_tensor(&format!("{pfx}.layer_multipliers"), 3)?;
    let sizes_v = read_i64_tensor(&format!("{pfx}.ngram_heads_vocab_sizes"), 16)?;
    let offs_v = read_i64_tensor(&format!("{pfx}.ngram_heads_offsets"), 16)?;
    validate_ple_row_coverage(&sizes_v, &offs_v, table_rows, label)?;
    let mult: [i64; 3] = mult_v
        .try_into()
        .map_err(|_| RuntimeError::Format(format!("PLE {label}: expected 3 multipliers")))?;
    let sizes: [i64; 16] = sizes_v
        .try_into()
        .map_err(|_| RuntimeError::Format(format!("PLE {label}: expected 16 head sizes")))?;
    let offs: [i64; 16] = offs_v
        .try_into()
        .map_err(|_| RuntimeError::Format(format!("PLE {label}: expected 16 head offsets")))?;
    Ok(VerifiedPleMetadata {
        mult,
        sizes,
        offs,
        eos: eos as u32,
        ple_hdim,
        vocab,
        table_rows,
    })
}

#[cfg(test)]
#[path = "open_ple_guards_tests.rs"]
mod tests;
