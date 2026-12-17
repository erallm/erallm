//! Private macOS preflight and post-load validation for Metal PLE layers:
//! single-PLE-layer cap (matching `erallm-cuda`), effective projection membership across
//! overlays and base, and exact `[hc * D, D]` / `[D, D]` projection shape enforcement across
//! affine, FRT, raw BF16, and STQ trellis families.

use std::path::Path;

use erallm_runtime::{Result, RuntimeError};

use super::open_guards::TensorShapeDesc;
use super::store_preflight::{store_tensor_desc, TensorOrigin};

const PLE_FRT_SUFFIXES: [&str; 7] = ["p3", "d3", "p4", "s4", "p5", "s4p", "sc"];
const PLE_ALL_SUFFIXES: [&str; 13] = [
    "weight", "scales", "biases", "trellis", "suh", "svh", "p3", "d3", "p4", "s4", "p5", "s4p",
    "sc",
];

/// Expected `[N, K]` geometry for one enabled trunk layer's PLE `key_proj` and `value_proj`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PleProjDims {
    pub key_n: usize,
    pub value_n: usize,
    pub k: usize,
}

impl PleProjDims {
    pub(crate) fn from_model_cfg(mcfg: &crate::model_cfg::ModelCfg) -> Result<Self> {
        let key_n = mcfg.hc.checked_mul(mcfg.d).ok_or_else(|| {
            RuntimeError::Format(format!(
                "PLE key_proj row count overflow (hc={}, d={})",
                mcfg.hc, mcfg.d
            ))
        })?;
        if key_n == 0 || mcfg.d == 0 {
            return Err(RuntimeError::Format(format!(
                "invalid PLE projection geometry (hc={}, d={})",
                mcfg.hc, mcfg.d
            )));
        }
        Ok(Self {
            key_n,
            value_n: mcfg.d,
            k: mcfg.d,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PleProjFamily {
    Affine {
        k: usize,
        bits: usize,
        gs: usize,
    },
    AffineFrt {
        np: usize,
        nc: usize,
        ng: usize,
        origin: usize,
    },
    RawBf16,
    Trellis,
}

/// Metal allocates one shared 16-row PLE convolution ring and one shared `model.ng` hash state,
/// so at most one distinct enabled trunk PLE layer is supported (matching `erallm-cuda`).
pub(crate) fn validate_metal_single_ple(layer_has_ple: &[bool]) -> Result<()> {
    let mut first_ple: Option<usize> = None;
    for (idx, &enabled) in layer_has_ple.iter().enumerate() {
        if enabled {
            let ple_id = idx + 1;
            match first_ple {
                None => first_ple = Some(ple_id),
                Some(prev) => {
                    return Err(RuntimeError::Config(format!(
                        "Metal engine supports at most 1 PLE layer, got conflicting layers {prev} and {ple_id}"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn resolve_layer_tensor_with_origin<'a, M>(
    name: &str,
    overlays: &[&'a M],
    base: &'a M,
    ov_ok: impl Fn(&str) -> bool,
    get: impl Fn(&'a M, &str) -> Option<TensorShapeDesc<'a>>,
) -> Option<(TensorOrigin, TensorShapeDesc<'a>)> {
    if ov_ok(name) {
        for (idx, &ov) in overlays.iter().enumerate() {
            if let Some(desc) = get(ov, name) {
                return Some((TensorOrigin::Overlay(idx), desc));
            }
        }
    }
    get(base, name).map(|desc| (TensorOrigin::Base, desc))
}

#[allow(clippy::too_many_arguments)]
fn validate_ple_affine_triplet<'a>(
    base_name: &str,
    expected_shape: (usize, usize),
    label: &str,
    w: (TensorOrigin, TensorShapeDesc<'a>),
    s: (TensorOrigin, TensorShapeDesc<'a>),
    b: (TensorOrigin, TensorShapeDesc<'a>),
    has_frt_in_ov3: bool,
    has_frt_outside_ov3: bool,
    frt_overlay_idx: Option<usize>,
    fetch_ov3: &impl Fn(&str) -> Option<(TensorOrigin, TensorShapeDesc<'a>)>,
    gs_hint: impl Fn(TensorOrigin, &str) -> Option<usize>,
) -> Result<PleProjFamily> {
    let (expected_n, expected_k) = expected_shape;
    let ((w_o, w_d), (s_o, s_d), (b_o, b_d)) = (w, s, b);
    if w_o != s_o || w_o != b_o {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: mixed-origin affine PLE projection (weight={}, scales={}, biases={})",
            w_o.label(),
            s_o.label(),
            b_o.label()
        )));
    }
    if w_d.dtype != "U32" || s_d.dtype != "BF16" || b_d.dtype != "BF16" {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: invalid affine PLE projection dtypes (weight={}, scales={}, biases={}; expected U32/BF16/BF16)",
            w_d.dtype, s_d.dtype, b_d.dtype
        )));
    }
    if has_frt_in_ov3 {
        if has_frt_outside_ov3 {
            return Err(RuntimeError::Format(format!(
                "{label}: {base_name}: FRT PLE planes outside route-A overlay (Q38_DENSE3 / Q38_MOE_MIX) shadow active FRT overlay"
            )));
        }
        return validate_ple_frt_planes(
            base_name,
            expected_shape,
            frt_overlay_idx,
            label,
            fetch_ov3,
        );
    }
    if w_d.shape.len() != 2
        || s_d.shape.len() != 2
        || b_d.shape.len() != 2
        || w_d.shape[0] != s_d.shape[0]
        || s_d.shape != b_d.shape
    {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: invalid affine PLE shapes (weight={:?}, scales={:?}, biases={:?})",
            w_d.shape, s_d.shape, b_d.shape
        )));
    }
    let (wc, ng) = (w_d.shape[1], s_d.shape[1]);
    let hint = gs_hint(w_o, base_name);
    let Some((gs, bits)) = crate::st::infer_affine_gs_bits(wc, ng, hint) else {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: cannot infer affine (gs, bits) from wc={wc}, ng={ng}, hint={hint:?}"
        )));
    };
    let k = ng.checked_mul(gs).ok_or_else(|| {
        RuntimeError::Format(format!(
            "{label}: {base_name}: affine input dimension overflow (ng={ng}, gs={gs})"
        ))
    })?;
    if w_d.shape[0] != expected_n || k != expected_k {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: affine PLE projection shape [{}, {k}] != expected [{expected_n}, {expected_k}]",
            w_d.shape[0]
        )));
    }
    if !matches!((bits, gs), (8, 64 | 128) | (4, 64)) {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: unsupported affine PLE quantization (bits={bits}, gs={gs}; expected 8-bit g64/g128 or 4-bit g64)"
        )));
    }
    if has_frt_outside_ov3 {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: FRT PLE planes must reside in route-A overlay (Q38_DENSE3 / Q38_MOE_MIX), not base or Q38_DENSE4"
        )));
    }
    Ok(PleProjFamily::Affine { k, bits, gs })
}

#[allow(clippy::too_many_arguments)]
fn validate_ple_trellis_triplet<'a>(
    base_name: &str,
    expected_shape: (usize, usize),
    label: &str,
    tr: Option<(TensorOrigin, TensorShapeDesc<'a>)>,
    su: Option<(TensorOrigin, TensorShapeDesc<'a>)>,
    sv: Option<(TensorOrigin, TensorShapeDesc<'a>)>,
    has_frt_any: bool,
) -> Result<PleProjFamily> {
    let (expected_n, expected_k) = expected_shape;
    if has_frt_any {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: conflicting tensor families (STQ .trellis/.suh/.svh present alongside FRT overlay planes)"
        )));
    }
    let (Some((tr_o, tr_d)), Some((su_o, su_d)), Some((sv_o, sv_d))) = (tr, su, sv) else {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: incomplete STQ trellis PLE projection (trellis={}, suh={}, svh={})",
            tr.is_some(),
            su.is_some(),
            sv.is_some()
        )));
    };
    if tr_o != TensorOrigin::Base || su_o != TensorOrigin::Base || sv_o != TensorOrigin::Base {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: STQ trellis PLE projection must reside in base store (trellis={}, suh={}, svh={})",
            tr_o.label(),
            su_o.label(),
            sv_o.label()
        )));
    }
    crate::stq::validate_dense_stq_tensor(
        base_name,
        tr_d.dtype,
        tr_d.shape,
        tr_d.byte_len as u64,
        su_d.dtype,
        su_d.shape,
        su_d.byte_len as u64,
        sv_d.dtype,
        sv_d.shape,
        sv_d.byte_len as u64,
        Some((expected_k, expected_n)),
        true,
    )
    .map_err(|e| RuntimeError::Format(format!("{label}: {e}")))?;
    Ok(PleProjFamily::Trellis)
}

#[allow(clippy::too_many_arguments)]
fn classify_effective_ple_proj<'a, M>(
    base_name: &str,
    expected_shape: (usize, usize),
    overlays: &[&'a M],
    frt_overlay_idx: Option<usize>,
    base: &'a M,
    label: &str,
    ov_ok: impl Fn(&str) -> bool + Copy,
    get: impl Fn(&'a M, &str) -> Option<TensorShapeDesc<'a>> + Copy,
    gs_hint: impl Fn(TensorOrigin, &str) -> Option<usize> + Copy,
) -> Result<Option<PleProjFamily>> {
    let (expected_n, expected_k) = expected_shape;
    let fetch = |suffix: &str| {
        resolve_layer_tensor_with_origin(
            &format!("{base_name}.{suffix}"),
            overlays,
            base,
            ov_ok,
            get,
        )
    };
    let fetch_ov3 = |suffix: &str| {
        let idx = frt_overlay_idx?;
        let name = format!("{base_name}.{suffix}");
        if !ov_ok(&name) {
            return None;
        }
        let ov = *overlays.get(idx)?;
        get(ov, &name).map(|desc| (TensorOrigin::Overlay(idx), desc))
    };
    let has_frt_in_ov3 = PLE_FRT_SUFFIXES.iter().any(|suf| fetch_ov3(suf).is_some());
    let has_frt_outside_ov3 = PLE_FRT_SUFFIXES.iter().any(|suf| {
        let name = format!("{base_name}.{suf}");
        if get(base, &name).is_some() {
            return true;
        }
        ov_ok(&name)
            && overlays
                .iter()
                .enumerate()
                .any(|(idx, &ov)| Some(idx) != frt_overlay_idx && get(ov, &name).is_some())
    });
    let (w, s, b) = (fetch("weight"), fetch("scales"), fetch("biases"));
    let (tr, su, sv) = (fetch("trellis"), fetch("suh"), fetch("svh"));
    let has_stq_any = tr.is_some() || su.is_some() || sv.is_some();
    let has_frt_any = has_frt_in_ov3 || has_frt_outside_ov3;

    if let Err(msg) = crate::eng::check_tensor_family_conflict(
        base_name,
        w.is_some(),
        s.is_some(),
        b.is_some(),
        has_stq_any,
    ) {
        return Err(RuntimeError::Format(format!("{label}: {msg}")));
    }
    if has_stq_any {
        return validate_ple_trellis_triplet(
            base_name,
            expected_shape,
            label,
            tr,
            su,
            sv,
            has_frt_any,
        )
        .map(Some);
    }
    if let Some((w_o, w_d)) = w {
        if let (Some(sv), Some(bv)) = (s, b) {
            return validate_ple_affine_triplet(
                base_name,
                expected_shape,
                label,
                (w_o, w_d),
                sv,
                bv,
                has_frt_in_ov3,
                has_frt_outside_ov3,
                frt_overlay_idx,
                &fetch_ov3,
                gs_hint,
            )
            .map(Some);
        }
        if has_frt_any {
            return Err(RuntimeError::Format(format!(
                "{label}: {base_name}: conflicting tensor families (raw .weight without affine scales/biases alongside FRT overlay planes)"
            )));
        }
        if w_d.dtype != "BF16" || w_d.shape.len() != 2 {
            return Err(RuntimeError::Format(format!(
                "{label}: {base_name}: PLE .weight dtype '{}' rank {} without affine .scales/.biases (expected rank-2 BF16 raw dense or U32 affine triplet)",
                w_d.dtype,
                w_d.shape.len()
            )));
        }
        if expected_k == 0
            || !expected_k.is_multiple_of(32)
            || w_d.shape != [expected_n, expected_k]
        {
            return Err(RuntimeError::Format(format!(
                "{label}: {base_name}: raw BF16 PLE projection shape {:?} != expected [{expected_n}, {expected_k}]",
                w_d.shape
            )));
        }
        return Ok(Some(PleProjFamily::RawBf16));
    }
    if has_frt_any {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: orphan FRT overlay planes without effective PLE projection"
        )));
    }
    Ok(None)
}

fn validate_ple_frt_planes<'a>(
    base_name: &str,
    expected_shape: (usize, usize),
    frt_overlay_idx: Option<usize>,
    label: &str,
    fetch: &impl Fn(&str) -> Option<(TensorOrigin, TensorShapeDesc<'a>)>,
) -> Result<PleProjFamily> {
    let (expected_n, expected_k) = expected_shape;
    let (pn, dn, np, exp_d_dtype, dsz, exp_gs) = if fetch("p4").is_some() {
        ("p4", "s4", 4usize, "U32", 4usize, 64usize)
    } else if fetch("p3").is_some() {
        (
            "p3",
            "d3",
            3usize,
            "F16",
            2usize,
            if expected_k.is_multiple_of(128) {
                128
            } else {
                64
            },
        )
    } else {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: incomplete FRT PLE overlay (expected .p3 + .d3 or .p4 + .s4)"
        )));
    };
    let (Some((p_o, p_d)), Some((d_o, d_d))) = (fetch(pn), fetch(dn)) else {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: incomplete FRT PLE overlay (.{pn} present without .{dn})"
        )));
    };
    if let Some(extra) = PLE_FRT_SUFFIXES
        .into_iter()
        .find(|&suf| suf != pn && suf != dn && fetch(suf).is_some())
    {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: conflicting FRT plane '.{extra}' alongside '.{pn}'/'.{dn}'"
        )));
    }
    let Some(expected_origin) = frt_overlay_idx else {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: FRT plane .{pn} requires route-A overlay (Q38_DENSE3 / Q38_MOE_MIX)"
        )));
    };
    if p_o != TensorOrigin::Overlay(expected_origin)
        || d_o != TensorOrigin::Overlay(expected_origin)
    {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: FRT PLE overlay origin mismatch (.{pn}={}, .{dn}={})",
            p_o.label(),
            d_o.label()
        )));
    }
    if p_d.dtype != "U32" || d_d.dtype != exp_d_dtype {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: invalid FRT PLE dtypes (.{pn}={}, .{dn}={}; expected U32/{exp_d_dtype})",
            p_d.dtype, d_d.dtype
        )));
    }
    if p_d.shape.len() != 3
        || d_d.shape.len() != 2
        || p_d.shape[0] != np
        || p_d.shape[1] == 0
        || p_d.shape[2] == 0
        || d_d.shape[0] == 0
        || d_d.shape[1] != p_d.shape[2]
    {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: invalid FRT PLE shapes (.{pn}={:?}, .{dn}={:?})",
            p_d.shape, d_d.shape
        )));
    }
    let frt_k = p_d.shape[1].checked_mul(32).ok_or_else(|| {
        RuntimeError::Format(format!(
            "{label}: {base_name}: FRT PLE input dimension overflow (nc={})",
            p_d.shape[1]
        ))
    })?;
    let frt_n = p_d.shape[2];
    let frt_ng = d_d.shape[0];
    if frt_n != expected_n || frt_k != expected_k {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: FRT PLE projection shape [{frt_n}, {frt_k}] (ng={frt_ng}) != expected [{expected_n}, {expected_k}]"
        )));
    }
    if !expected_k.is_multiple_of(frt_ng) || expected_k / frt_ng != exp_gs {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: FRT PLE .{pn}/.{dn} ng={frt_ng} implies unsupported group_size for K={expected_k} (expected gs={exp_gs})"
        )));
    }
    let want_p_bytes = np
        .checked_mul(p_d.shape[1])
        .and_then(|v| v.checked_mul(frt_n))
        .and_then(|v| v.checked_mul(4));
    let want_d_bytes = frt_ng.checked_mul(frt_n).and_then(|v| v.checked_mul(dsz));
    if want_p_bytes != Some(p_d.byte_len) || want_d_bytes != Some(d_d.byte_len) {
        return Err(RuntimeError::Format(format!(
            "{label}: {base_name}: FRT PLE payload bytes (.{pn}={}, .{dn}={}) != expected ({want_p_bytes:?}, {want_d_bytes:?})",
            p_d.byte_len, d_d.byte_len
        )));
    }
    Ok(PleProjFamily::AffineFrt {
        np,
        nc: p_d.shape[1],
        ng: frt_ng,
        origin: expected_origin,
    })
}

/// Verify single-PLE-layer cap and that every trunk layer `0..layer_has_ple.len()` has exact
/// `[key_n, k]` / `[value_n, k]` PLE `key_proj`/`value_proj` projections in the effective store
/// on exactly the layers where `layer_has_ple[layer]` is `true`. Keeps `language_model.mtp.*` separate.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_effective_ple_membership_with<'a, M>(
    base: &'a M,
    overlays: &[&'a M],
    frt_overlay_idx: Option<usize>,
    layer_has_ple: &[bool],
    dims: PleProjDims,
    label: &str,
    ov_ok: impl Fn(&str) -> bool + Copy,
    get: impl Fn(&'a M, &str) -> Option<TensorShapeDesc<'a>> + Copy,
) -> Result<()> {
    validate_effective_ple_membership_with_hints(
        base,
        overlays,
        frt_overlay_idx,
        layer_has_ple,
        dims,
        label,
        ov_ok,
        get,
        |_, _| None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_effective_ple_membership_with_hints<'a, M>(
    base: &'a M,
    overlays: &[&'a M],
    frt_overlay_idx: Option<usize>,
    layer_has_ple: &[bool],
    dims: PleProjDims,
    label: &str,
    ov_ok: impl Fn(&str) -> bool + Copy,
    get: impl Fn(&'a M, &str) -> Option<TensorShapeDesc<'a>> + Copy,
    gs_hint: impl Fn(TensorOrigin, &str) -> Option<usize> + Copy,
) -> Result<()> {
    validate_metal_single_ple(layer_has_ple)?;
    for (layer, &expected) in layer_has_ple.iter().enumerate() {
        let pfx = format!("language_model.model.layers.{layer}.ple");
        let k_base = format!("{pfx}.key_proj");
        let v_base = format!("{pfx}.value_proj");
        if !expected {
            let found: Vec<String> = [(&k_base, "key_proj"), (&v_base, "value_proj")]
                .into_iter()
                .filter_map(|(b, kind)| {
                    PLE_ALL_SUFFIXES
                        .into_iter()
                        .find(|suf| {
                            resolve_layer_tensor_with_origin(
                                &format!("{b}.{suf}"),
                                overlays,
                                base,
                                ov_ok,
                                get,
                            )
                            .is_some()
                        })
                        .map(|suf| format!("{kind}.{suf}"))
                })
                .collect();
            if !found.is_empty() {
                return Err(RuntimeError::Format(format!(
                    "{label}: undeclared PLE projection on layer {layer} ({pfx}, found {}); layer {} is not in ple_layer_ids",
                    found.join(", "),
                    layer + 1
                )));
            }
            continue;
        }
        let k_fam = classify_effective_ple_proj(
            &k_base,
            (dims.key_n, dims.k),
            overlays,
            frt_overlay_idx,
            base,
            label,
            ov_ok,
            get,
            gs_hint,
        )?;
        let v_fam = classify_effective_ple_proj(
            &v_base,
            (dims.value_n, dims.k),
            overlays,
            frt_overlay_idx,
            base,
            label,
            ov_ok,
            get,
            gs_hint,
        )?;
        match (k_fam, v_fam) {
            (Some(kf), Some(vf)) if kf == vf => {}
            (Some(kf), Some(vf)) => {
                return Err(RuntimeError::Format(format!(
                    "{label}: {pfx}: PLE key_proj ({kf:?}) and value_proj ({vf:?}) mix projection families or quantization"
                )));
            }
            (None, None) => {
                return Err(RuntimeError::Format(format!(
                    "{label}: missing declared PLE projections (key_proj, value_proj) on layer {layer} ({pfx}; ple_layer_id={})",
                    layer + 1
                )));
            }
            (Some(_), None) | (None, Some(_)) => {
                let missing = if k_fam.is_none() {
                    "key_proj"
                } else {
                    "value_proj"
                };
                return Err(RuntimeError::Format(format!(
                    "{label}: missing declared PLE projection '{missing}' on layer {layer} ({pfx}; ple_layer_id={})",
                    layer + 1
                )));
            }
        }
    }
    Ok(())
}

/// Validate effective trunk PLE projection membership and exact `[hc * D, D]` / `[D, D]` shapes
/// against `layer_has_ple` using `ov_layer_ok`.
pub(crate) fn validate_effective_ple_membership(
    store: &crate::st::Store,
    overlays: &[crate::st::Store],
    frt_overlay_idx: Option<usize>,
    layer_has_ple: &[bool],
    dims: PleProjDims,
    checkpoint_dir: &Path,
) -> Result<()> {
    let ov_refs: Vec<&crate::st::Store> = overlays.iter().collect();
    let label = checkpoint_dir.display().to_string();
    validate_effective_ple_membership_with_hints(
        store,
        &ov_refs,
        frt_overlay_idx,
        layer_has_ple,
        dims,
        &label,
        crate::eng::ov_layer_ok,
        store_tensor_desc,
        |origin, base_name| match origin {
            TensorOrigin::Base => store.affine_gs_hint(base_name),
            TensorOrigin::Overlay(idx) => {
                overlays.get(idx).and_then(|o| o.affine_gs_hint(base_name))
            }
        },
    )
}

/// Verify that the actual loaded per-layer PLE mask matches `checkpoint.layer_has_ple()` per index
/// and obeys the Metal single-PLE-layer cap.
pub(crate) fn validate_loaded_ple_mask(expected: &[bool], actual: &[bool]) -> Result<()> {
    validate_metal_single_ple(expected)?;
    validate_metal_single_ple(actual)?;
    if expected == actual {
        return Ok(());
    }
    if expected.len() != actual.len() {
        return Err(RuntimeError::Config(format!(
            "loaded PLE mask length {} != expected {}",
            actual.len(),
            expected.len()
        )));
    }
    let missing: Vec<usize> = (0..expected.len())
        .filter(|&l| expected[l] && !actual[l])
        .collect();
    let unexpected: Vec<usize> = (0..expected.len())
        .filter(|&l| !expected[l] && actual[l])
        .collect();
    Err(RuntimeError::Config(format!(
        "loaded PLE layer mask mismatches checkpoint ple_layer_ids (missing_layers={missing:?}, unexpected_layers={unexpected:?})"
    )))
}
