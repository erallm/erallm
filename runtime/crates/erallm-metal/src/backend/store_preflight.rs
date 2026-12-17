//! Private macOS preflight for overlay store opening and effective tensor descriptor validation:
//! nonpublishing overlay staging, effective `embed_tokens` group-64 triplet validation (P0.1/P1.1),
//! effective `lm_head` validation, and Recipe B raw-dense detection.

use std::env::VarError;
use std::path::Path;

use erallm_runtime::{ModelConfig, Result, RuntimeError};

use super::open_guards::{
    resolve_overlay_plan_from_lookup, validate_effective_lm_head, TensorShapeDesc,
};
use super::open_ple_guards::{
    dir_contains_suffix, mix_keep_tensor, validate_s4d_as_env, verify_mix_signs_and_files,
    OverlayPlan, ParsedMoeMix,
};

pub(crate) const EMBED_TOKENS_BASE: &str = "language_model.model.embed_tokens";
pub(crate) const EMBED_WEIGHT_KEY: &str = "language_model.model.embed_tokens.weight";
pub(crate) const EMBED_SCALES_KEY: &str = "language_model.model.embed_tokens.scales";
pub(crate) const EMBED_BIASES_KEY: &str = "language_model.model.embed_tokens.biases";
pub(crate) const METAL_EMBED_GROUP_SIZE: usize = 64;

/// Store origin of an effective tensor resolved via `Q38_DENSE4` -> `ov3` -> base precedence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TensorOrigin {
    Overlay(usize),
    Base,
}

impl TensorOrigin {
    pub(crate) fn label(self) -> String {
        match self {
            Self::Overlay(idx) => format!("overlay[{idx}]"),
            Self::Base => "base".into(),
        }
    }
}

/// Manifest declaration state for `language_model.model.embed_tokens` on the effective store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EmbedManifestDecl<'a> {
    /// Store has no manifest (non-manifest research overlay).
    NoManifest,
    /// Store has a manifest, but `EMBED_TOKENS_BASE` is absent (e.g., separate `raw` tensors).
    Missing,
    /// Store has a manifest declaring `EMBED_TOKENS_BASE`.
    Declared(EmbedCodecDecl<'a>),
}

/// Manifest declaration metadata for `language_model.model.embed_tokens` on the effective store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EmbedCodecDecl<'a> {
    pub codec: &'a str,
    pub bits: Option<usize>,
    pub group_size: Option<usize>,
    pub shape: &'a [usize],
}

/// Parse optional `Q38_EMB_Q8` (`"0"` -> 4-bit, `"1"` -> 8-bit) without panicking or mutating globals.
pub(crate) fn parse_emb_q8_env(
    raw: std::result::Result<String, VarError>,
) -> Result<Option<usize>> {
    match raw {
        Ok(v) if v == "0" => Ok(Some(4)),
        Ok(v) if v == "1" => Ok(Some(8)),
        Ok(v) => Err(RuntimeError::Config(format!(
            "Q38_EMB_Q8={v}: expected 0 | 1"
        ))),
        Err(VarError::NotPresent) => Ok(None),
        Err(VarError::NotUnicode(_)) => Err(RuntimeError::Config(
            "invalid Q38_EMB_Q8: non-UTF-8 value".into(),
        )),
    }
}

pub(crate) fn store_tensor_desc<'a>(
    store: &'a crate::st::Store,
    name: &str,
) -> Option<TensorShapeDesc<'a>> {
    let info = store.t.get(name)?;
    let byte_len = info.end.checked_sub(info.start)?;
    Some(TensorShapeDesc {
        dtype: &info.dtype,
        shape: &info.shape,
        byte_len,
    })
}

pub(crate) fn store_embed_decl(store: &crate::st::Store) -> EmbedManifestDecl<'_> {
    let Some(manifest) = store.manifest.as_deref() else {
        return EmbedManifestDecl::NoManifest;
    };
    let Some(spec) = manifest.tensors.get(EMBED_TOKENS_BASE) else {
        return EmbedManifestDecl::Missing;
    };
    EmbedManifestDecl::Declared(EmbedCodecDecl {
        codec: &spec.codec,
        bits: spec.bits.map(usize::from),
        group_size: spec.group_size,
        shape: &spec.shape,
    })
}

pub(crate) fn open_mix_overlay_store(mix: &ParsedMoeMix) -> Result<crate::st::Store> {
    let (d0, files, lut0) = verify_mix_signs_and_files(mix)?;
    crate::st::Store::try_open_filtered_staged(&d0, files, &|f, k| {
        mix_keep_tensor(f, k, &mix.layers, lut0.as_deref())
    })
    .map_err(RuntimeError::Format)
}

pub(crate) fn open_overlay_stores_from_lookup<F>(
    get_env: F,
) -> Result<(OverlayPlan, Vec<crate::st::Store>, Option<usize>)>
where
    F: Fn(&str) -> Option<String>,
{
    let plan =
        resolve_overlay_plan_from_lookup(&get_env, |p| std::fs::read(p), dir_contains_suffix)?;
    let mut overlays = Vec::new();
    let mut frt_overlay_idx = None;
    if let Some(d4) = &plan.dense4_dir {
        overlays.push(crate::st::Store::try_open_staged(d4).map_err(RuntimeError::Format)?);
    }
    if let Some(mix) = &plan.moe_mix {
        frt_overlay_idx = Some(overlays.len());
        overlays.push(open_mix_overlay_store(mix)?);
    } else if let Some(d3) = &plan.dense3_dir {
        let st3 = crate::st::Store::try_open_staged(d3).map_err(RuntimeError::Format)?;
        if st3.t.keys().any(|k| k.ends_with(".s4p")) {
            validate_s4d_as_env(&get_env)?;
        }
        frt_overlay_idx = Some(overlays.len());
        overlays.push(st3);
    }
    Ok((plan, overlays, frt_overlay_idx))
}

pub(crate) fn open_overlay_stores() -> Result<(OverlayPlan, Vec<crate::st::Store>, Option<usize>)> {
    open_overlay_stores_from_lookup(|k| std::env::var(k).ok())
}

fn resolve_effective_tensor_with_origin<'a, M>(
    name: &str,
    overlays: &[&'a M],
    base: &'a M,
    get: impl Fn(&'a M, &str) -> Option<TensorShapeDesc<'a>>,
) -> Option<(TensorOrigin, TensorShapeDesc<'a>)> {
    for (idx, &ov) in overlays.iter().enumerate() {
        if let Some(desc) = get(ov, name) {
            return Some((TensorOrigin::Overlay(idx), desc));
        }
    }
    get(base, name).map(|desc| (TensorOrigin::Base, desc))
}

fn validate_embed_triplet_shapes(
    vocab: usize,
    hidden_size: usize,
    label: &str,
    w_desc: TensorShapeDesc<'_>,
    s_desc: TensorShapeDesc<'_>,
    b_desc: TensorShapeDesc<'_>,
) -> Result<usize> {
    if w_desc.dtype != "U32" {
        return Err(RuntimeError::Format(format!(
            "{label}: unsupported embed_tokens.weight dtype '{}' (expected 'U32')",
            w_desc.dtype
        )));
    }
    for (suffix, desc) in [("scales", s_desc), ("biases", b_desc)] {
        if desc.dtype != "BF16" {
            return Err(RuntimeError::Format(format!(
                "{label}: unsupported embed_tokens.{suffix} dtype '{}' (expected 'BF16')",
                desc.dtype
            )));
        }
    }
    let groups = hidden_size / METAL_EMBED_GROUP_SIZE;
    let expect_sb_bytes = vocab
        .checked_mul(groups)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| {
            RuntimeError::Format(format!(
                "{label}: embed_tokens scales/biases byte size overflow"
            ))
        })?;
    for (suffix, desc) in [("scales", s_desc), ("biases", b_desc)] {
        if desc.shape != [vocab, groups] || desc.byte_len != expect_sb_bytes {
            return Err(RuntimeError::Format(format!(
                "{label}: embed_tokens.{suffix} shape {:?} ({}B) != expected [{vocab}, {groups}] ({expect_sb_bytes}B) for hidden_size={hidden_size} group_size={METAL_EMBED_GROUP_SIZE}",
                desc.shape, desc.byte_len
            )));
        }
    }
    let cols_4 = hidden_size / 8;
    let cols_8 = hidden_size / 4;
    let (bits, w_cols) = if w_desc.shape == [vocab, cols_4] {
        (4usize, cols_4)
    } else if w_desc.shape == [vocab, cols_8] {
        (8usize, cols_8)
    } else {
        return Err(RuntimeError::Format(format!(
            "{label}: embed_tokens.weight shape {:?} != expected [{vocab}, {cols_4}] (4-bit) or [{vocab}, {cols_8}] (8-bit) for hidden_size={hidden_size}",
            w_desc.shape
        )));
    };
    let expect_w_bytes = vocab
        .checked_mul(w_cols)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            RuntimeError::Format(format!("{label}: embed_tokens.weight byte size overflow"))
        })?;
    if w_desc.byte_len != expect_w_bytes {
        return Err(RuntimeError::Format(format!(
            "{label}: embed_tokens.weight byte len {}B != expected {expect_w_bytes}B for shape [{vocab}, {w_cols}]",
            w_desc.byte_len
        )));
    }
    Ok(bits)
}

fn reconcile_embed_manifest_decl(
    decl: EmbedCodecDecl<'_>,
    vocab: usize,
    hidden_size: usize,
    bits: usize,
    label: &str,
) -> Result<()> {
    if decl.codec != erallm_format::CODEC_AFFINE {
        return Err(RuntimeError::Format(format!(
            "{label}: manifest declares embed_tokens codec '{}' (Metal requires '{}' 4|8-bit group-{METAL_EMBED_GROUP_SIZE})",
            decl.codec, erallm_format::CODEC_AFFINE
        )));
    }
    if decl.group_size != Some(METAL_EMBED_GROUP_SIZE) {
        return Err(RuntimeError::Format(format!(
            "{label}: manifest declares embed_tokens group_size={:?} (Metal requires group_size={METAL_EMBED_GROUP_SIZE})",
            decl.group_size
        )));
    }
    if decl.bits != Some(bits) {
        return Err(RuntimeError::Format(format!(
            "{label}: manifest declares embed_tokens bits={:?} != resolved {bits}-bit weights",
            decl.bits
        )));
    }
    if decl.shape != [vocab, hidden_size] {
        return Err(RuntimeError::Format(format!(
            "{label}: manifest declares embed_tokens shape {:?} != expected [{vocab}, {hidden_size}]",
            decl.shape
        )));
    }
    Ok(())
}

/// Validate the effective overlay-resolved `embed_tokens.{weight,scales,biases}` triplet against
/// Metal's fixed group-64 shader contract (`k_embed` / `k_mtp_in`) BEFORE publishing any profile
/// or mutating process-wide globals.
///
/// Closes the ambiguous ratio alias bug (`4-bit g128` aliasing `8-bit g64`, `8-bit g32` aliasing
/// `4-bit g64`) by verifying `scales`/`biases` strictly against `[vocab, hidden_size / 64]` BF16
/// and `weight` against `[vocab, hidden_size / 8 | hidden_size / 4]` U32 with exact checked bytes,
/// rejecting mixed-origin triplets and BF16-only embeddings, reconciling against the origin store's
/// manifest codec declaration when present, and enforcing `Q38_EMB_Q8`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_effective_embed_tokens<'a, M>(
    base: &'a M,
    overlays: &[&'a M],
    vocab: usize,
    hidden_size: usize,
    label: &str,
    emb_q8_override: Option<usize>,
    get: impl Fn(&'a M, &str) -> Option<TensorShapeDesc<'a>> + Copy,
    get_decl: impl Fn(&'a M) -> EmbedManifestDecl<'a>,
) -> Result<usize> {
    if vocab == 0 || hidden_size == 0 || !hidden_size.is_multiple_of(METAL_EMBED_GROUP_SIZE) {
        return Err(RuntimeError::Format(format!(
            "{label}: invalid embed_tokens dimensions (vocab={vocab}, hidden_size={hidden_size}; Metal requires vocab > 0 and hidden_size divisible by {METAL_EMBED_GROUP_SIZE})"
        )));
    }
    let w = resolve_effective_tensor_with_origin(EMBED_WEIGHT_KEY, overlays, base, get);
    let s = resolve_effective_tensor_with_origin(EMBED_SCALES_KEY, overlays, base, get);
    let b = resolve_effective_tensor_with_origin(EMBED_BIASES_KEY, overlays, base, get);
    let Some((w_origin, w_desc)) = w else {
        return Err(RuntimeError::Format(format!(
            "{label}: missing required tensor '{EMBED_WEIGHT_KEY}'"
        )));
    };
    if w_desc.dtype != "U32" && (s.is_none() || b.is_none()) {
        return Err(RuntimeError::Format(format!(
            "{label}: unsupported embed_tokens layout (weight dtype '{}' without quantized U32/BF16 triplet; Metal requires affine 4-bit or 8-bit group-{METAL_EMBED_GROUP_SIZE} U32 weight with BF16 scales and biases)",
            w_desc.dtype
        )));
    }
    let Some((s_origin, s_desc)) = s else {
        return Err(RuntimeError::Format(format!(
            "{label}: missing required tensor '{EMBED_SCALES_KEY}'"
        )));
    };
    let Some((b_origin, b_desc)) = b else {
        return Err(RuntimeError::Format(format!(
            "{label}: missing required tensor '{EMBED_BIASES_KEY}'"
        )));
    };
    if w_origin != s_origin || w_origin != b_origin {
        return Err(RuntimeError::Format(format!(
            "{label}: mixed-origin embed_tokens triplet (weight={}, scales={}, biases={}); weight, scales, and biases must come from the same store",
            w_origin.label(),
            s_origin.label(),
            b_origin.label(),
        )));
    }
    let bits = validate_embed_triplet_shapes(vocab, hidden_size, label, w_desc, s_desc, b_desc)?;
    let origin_store = match w_origin {
        TensorOrigin::Overlay(idx) => overlays[idx],
        TensorOrigin::Base => base,
    };
    match get_decl(origin_store) {
        EmbedManifestDecl::NoManifest => {}
        EmbedManifestDecl::Missing => {
            return Err(RuntimeError::Format(format!(
                "{label}: manifest on {} declares no affine '{EMBED_TOKENS_BASE}' entry (Metal requires '{}' 4|8-bit group-{METAL_EMBED_GROUP_SIZE})",
                w_origin.label(),
                erallm_format::CODEC_AFFINE
            )));
        }
        EmbedManifestDecl::Declared(decl) => {
            reconcile_embed_manifest_decl(decl, vocab, hidden_size, bits, label)?;
        }
    }
    if let Some(want) = emb_q8_override {
        if want != bits {
            return Err(RuntimeError::Config(format!(
                "{label}: Q38_EMB_Q8 requests {want}-bit embed_tokens but effective {} holds {bits}-bit",
                w_origin.label()
            )));
        }
    }
    Ok(bits)
}

fn has_effective_recipe_b_raw_dense(
    store: &crate::st::Store,
    overlays: &[crate::st::Store],
) -> bool {
    let effective_info = |k: &str| {
        if crate::eng::ov_layer_ok(k) {
            if let Some(info) = overlays.iter().find_map(|o| o.t.get(k)) {
                return Some(info);
            }
        }
        store.t.get(k)
    };
    let is_raw = |k: &str| {
        effective_info(k).is_some_and(|i| {
            super::recipe_b_guards::is_recipe_b_raw_dense_key(k, &i.dtype, i.shape.len())
        })
    };
    store.t.keys().any(|k| is_raw(k))
        || overlays
            .iter()
            .flat_map(|o| o.t.keys())
            .any(|k| crate::eng::ov_layer_ok(k) && is_raw(k))
}

pub(crate) fn validate_store_tensors_with_overlays(
    store: &crate::st::Store,
    overlays: &[crate::st::Store],
    checkpoint_dir: &Path,
    config: &ModelConfig,
    emb_q8_override: Option<usize>,
) -> Result<(bool, usize)> {
    let ov_refs: Vec<&crate::st::Store> = overlays.iter().collect();
    let label = checkpoint_dir.display().to_string();
    let effective_emb_bits = validate_effective_embed_tokens(
        store,
        &ov_refs,
        config.vocab,
        config.hidden_size,
        &label,
        emb_q8_override,
        store_tensor_desc,
        store_embed_decl,
    )?;
    validate_effective_lm_head(
        store,
        &ov_refs,
        config.vocab,
        config.hidden_size,
        &label,
        store_tensor_desc,
    )?;
    let has_raw_dense = has_effective_recipe_b_raw_dense(store, overlays);
    Ok((has_raw_dense, effective_emb_bits))
}

/// Validated store preflight result returned before profile inspection or global mutation.
pub(crate) struct StorePreflight {
    pub overlay_plan: OverlayPlan,
    pub overlays: Vec<crate::st::Store>,
    pub frt_overlay_idx: Option<usize>,
    pub has_raw_dense: bool,
    pub effective_emb_bits: usize,
}

pub(crate) fn validate_store_tensors(
    store: &crate::st::Store,
    checkpoint_dir: &Path,
    config: &ModelConfig,
    emb_q8_override: Option<usize>,
) -> Result<StorePreflight> {
    // B1/M-B3b: Base store membership selects STQ vs affine (`Loader::has_stq`), while overlays
    // resolve individual head/embedding tensors (`Q38_DENSE4` -> `ov3` -> base) without mutating
    // process-wide `EMB_BITS`.
    let (overlay_plan, overlays, frt_overlay_idx) = open_overlay_stores()?;
    let (has_raw_dense, effective_emb_bits) = validate_store_tensors_with_overlays(
        store,
        &overlays,
        checkpoint_dir,
        config,
        emb_q8_override,
    )?;
    Ok(StorePreflight {
        overlay_plan,
        overlays,
        frt_overlay_idx,
        has_raw_dense,
        effective_emb_bits,
    })
}

#[cfg(test)]
#[path = "store_preflight_tests.rs"]
mod tests;
