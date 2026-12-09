use super::*;

fn collect_proj_groups(
    headers: &HashMap<String, HeaderTensor>,
    base: &str,
    expected_tiles: (usize, usize),
) -> Result<Vec<StqExpertGroupSrc>, String> {
    // Case 1: ungrouped `[512, IT, OT, rate_n]` (e.g. `mtp-0.safetensors`).
    let ungrouped_key = format!("{base}.trellis");
    if let Some(ht) = headers.get(&ungrouped_key) {
        return Ok(vec![parse_group_src(headers, base, 0, ht, expected_tiles)?]);
    }
    // Case 2: grouped `.g0`, `.g1`, ...
    let prefix = format!("{base}.g");
    let mut found: Vec<(usize, &HeaderTensor)> = headers
        .iter()
        .filter_map(|(k, ht)| {
            let rest = k.strip_prefix(&prefix)?;
            let g_str = rest.strip_suffix(".trellis")?;
            let gi: usize = g_str.parse().ok()?;
            Some((gi, ht))
        })
        .collect();
    if found.is_empty() {
        return Err(format!("no trellis groups found for {base}"));
    }
    found.sort_by_key(|(gi, _)| *gi);
    let mut out = Vec::with_capacity(found.len());
    for (expect_i, (gi, ht)) in found.into_iter().enumerate() {
        if gi != expect_i {
            return Err(format!(
                "{base}: non-contiguous group index g{gi} (expected g{expect_i})"
            ));
        }
        let gbase = format!("{base}.g{gi}");
        out.push(parse_group_src(
            headers,
            &gbase,
            gi as u16,
            ht,
            expected_tiles,
        )?);
    }
    Ok(out)
}

fn parse_group_src(
    headers: &HashMap<String, HeaderTensor>,
    gbase: &str,
    group_idx: u16,
    tr: &HeaderTensor,
    expected_tiles: (usize, usize),
) -> Result<StqExpertGroupSrc, String> {
    if tr.dtype != "U16" || tr.shape.len() != 4 {
        return Err(format!(
            "{gbase}.trellis: expected U16 rank-4, got {} {:?}",
            tr.dtype, tr.shape
        ));
    }
    let (count, in_tiles, out_tiles, rate_n) = (tr.shape[0], tr.shape[1], tr.shape[2], tr.shape[3]);
    if count == 0 {
        return Err(format!("{gbase}.trellis: expert count must be > 0"));
    }
    if (in_tiles, out_tiles) != expected_tiles {
        return Err(format!(
            "{gbase}.trellis: mismatched tile shape [{in_tiles}, {out_tiles}] != expected [{}, {}]",
            expected_tiles.0, expected_tiles.1
        ));
    }
    if !is_supported_stq_rate(rate_n) || trellis_w15_pair(rate_n).is_none() {
        return Err(format!(
            "{gbase}.trellis: unsupported STQ kernel rate_n={rate_n} (implemented: {STQ_SUPPORTED_RATES:?})"
        ));
    }
    let suh_key = format!("{gbase}.suh");
    let svh_key = format!("{gbase}.svh");
    let suh = headers
        .get(&suh_key)
        .ok_or_else(|| format!("missing {suh_key}"))?;
    let svh = headers
        .get(&svh_key)
        .ok_or_else(|| format!("missing {svh_key}"))?;
    let in_dim = in_tiles * 16;
    let out_dim = out_tiles * 16;
    if suh.dtype != "F16" || suh.shape != [count, in_dim] {
        return Err(format!(
            "{suh_key}: bad shape {} {:?} (expected F16 [{count}, {in_dim}])",
            suh.dtype, suh.shape
        ));
    }
    if svh.dtype != "F16" || svh.shape != [count, out_dim] {
        return Err(format!(
            "{svh_key}: bad shape {} {:?} (expected F16 [{count}, {out_dim}])",
            svh.dtype, svh.shape
        ));
    }
    let expect_tr_bytes = (count as u64)
        .checked_mul(in_tiles as u64)
        .and_then(|v| v.checked_mul(out_tiles as u64))
        .and_then(|v| v.checked_mul(rate_n as u64))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| format!("{gbase}.trellis: byte length overflow"))?;
    if tr.bytes != expect_tr_bytes {
        return Err(format!(
            "{gbase}.trellis: payload byte length {} != expected {expect_tr_bytes} for shape {:?}",
            tr.bytes, tr.shape
        ));
    }
    let expect_suh_bytes = (count as u64)
        .checked_mul(in_dim as u64)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| format!("{suh_key}: byte length overflow"))?;
    if suh.bytes != expect_suh_bytes {
        return Err(format!(
            "{suh_key}: payload byte length {} != expected {expect_suh_bytes} for shape {:?}",
            suh.bytes, suh.shape
        ));
    }
    let expect_svh_bytes = (count as u64)
        .checked_mul(out_dim as u64)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| format!("{svh_key}: byte length overflow"))?;
    if svh.bytes != expect_svh_bytes {
        return Err(format!(
            "{svh_key}: payload byte length {} != expected {expect_svh_bytes} for shape {:?}",
            svh.bytes, svh.shape
        ));
    }
    Ok(StqExpertGroupSrc {
        group_idx,
        count,
        in_tiles,
        out_tiles,
        rate_n,
        trellis_file: tr.file.clone(),
        trellis_off: tr.abs_off,
        suh_file: suh.file.clone(),
        suh_off: suh.abs_off,
        svh_file: svh.file.clone(),
        svh_off: svh.abs_off,
    })
}

#[cfg(test)]
pub(super) fn build_moe_layer_plan(
    headers: &HashMap<String, HeaderTensor>,
    pfx: &str,
    layer_idx: usize,
    is_mtp: bool,
) -> Result<StqMoeLayerPlan, String> {
    build_moe_layer_plan_cfg(
        headers,
        pfx,
        layer_idx,
        is_mtp,
        &crate::model_cfg::ModelCfg::qwen38_125b(),
    )
}

pub(super) fn build_moe_layer_plan_cfg(
    headers: &HashMap<String, HeaderTensor>,
    pfx: &str,
    layer_idx: usize,
    is_mtp: bool,
    cfg: &crate::model_cfg::ModelCfg,
) -> Result<StqMoeLayerPlan, String> {
    let ne = cfg.ne;
    let gu_tiles = (cfg.d_t16(), cfg.i_t16());
    let dn_tiles = (cfg.i_t16(), cfg.d_t16());
    let groups_g = collect_proj_groups(headers, &format!("{pfx}gate_proj"), gu_tiles)?;
    let groups_u = collect_proj_groups(headers, &format!("{pfx}up_proj"), gu_tiles)?;
    let groups_d = collect_proj_groups(headers, &format!("{pfx}down_proj"), dn_tiles)?;

    if groups_g.len() != groups_u.len() {
        return Err(format!(
            "{pfx}: gate group count {} != up {}",
            groups_g.len(),
            groups_u.len()
        ));
    }
    for (gg, gu) in groups_g.iter().zip(&groups_u) {
        if gg.count != gu.count
            || gg.rate_n != gu.rate_n
            || gg.in_tiles != gu.in_tiles
            || gg.out_tiles != gu.out_tiles
        {
            return Err(format!("{pfx}: gate/up mismatch at group {}", gg.group_idx));
        }
    }

    // Build contiguous gate/up pool plan (`em_g[ne]`): for each expert e, [gate | up] contiguous in each region.
    let mut em_g = vec![StqExpertMeta::default(); ne];
    let mut e_idx = 0usize;
    let mut tr_gu_u16 = 0u64;
    let mut su_gu_u16 = 0u64;
    let mut sv_gu_u16 = 0u64;
    for gg in &groups_g {
        let per_tr_one = (gg.in_tiles * gg.out_tiles * gg.rate_n) as u64;
        let per_su_one = (gg.in_tiles * 16) as u64;
        let per_sv_one = (gg.out_tiles * 16) as u64;
        for le in 0..gg.count {
            if e_idx >= ne {
                return Err(format!("{pfx}: gate/up experts exceed {ne}"));
            }
            em_g[e_idx] = StqExpertMeta {
                rate_n: gg.rate_n as u16,
                group_idx: gg.group_idx,
                local_e: le as u16,
                _pad: 0,
                trellis_u16_off: tr_gu_u16,
                suh_off: su_gu_u16,
                svh_off: sv_gu_u16,
            };
            tr_gu_u16 += 2 * per_tr_one;
            su_gu_u16 += 2 * per_su_one;
            sv_gu_u16 += 2 * per_sv_one;
            e_idx += 1;
        }
    }
    if e_idx != ne {
        return Err(format!("{pfx}: gate/up expert sum {e_idx} != {ne}"));
    }

    // Build independent contiguous down pool plan (`em_d[ne]`): supports asymmetric n_gu != n_dn.
    let mut em_d = vec![StqExpertMeta::default(); ne];
    let mut ed_idx = 0usize;
    let mut tr_dn_u16 = 0u64;
    let mut su_dn_u16 = 0u64;
    let mut sv_dn_u16 = 0u64;
    for gd in &groups_d {
        let per_tr = (gd.in_tiles * gd.out_tiles * gd.rate_n) as u64;
        let per_su = (gd.in_tiles * 16) as u64;
        let per_sv = (gd.out_tiles * 16) as u64;
        for le in 0..gd.count {
            if ed_idx >= ne {
                return Err(format!("{pfx}: down experts exceed {ne}"));
            }
            em_d[ed_idx] = StqExpertMeta {
                rate_n: gd.rate_n as u16,
                group_idx: gd.group_idx,
                local_e: le as u16,
                _pad: 0,
                trellis_u16_off: tr_dn_u16,
                suh_off: su_dn_u16,
                svh_off: sv_dn_u16,
            };
            tr_dn_u16 += per_tr;
            su_dn_u16 += per_su;
            sv_dn_u16 += per_sv;
            ed_idx += 1;
        }
    }
    if ed_idx != ne {
        return Err(format!("{pfx}: down expert sum {ed_idx} != {ne}"));
    }

    let trellis_gu_bytes = tr_gu_u16 * 2;
    let suh_gu_bytes = su_gu_u16 * 2;
    let svh_gu_bytes = sv_gu_u16 * 2;
    let pool_bytes_gu =
        align256(trellis_gu_bytes) + align256(suh_gu_bytes) + align256(svh_gu_bytes);

    let trellis_dn_bytes = tr_dn_u16 * 2;
    let suh_dn_bytes = su_dn_u16 * 2;
    let svh_dn_bytes = sv_dn_u16 * 2;
    let pool_bytes_dn =
        align256(trellis_dn_bytes) + align256(suh_dn_bytes) + align256(svh_dn_bytes);

    Ok(StqMoeLayerPlan {
        layer_idx,
        is_mtp,
        num_experts: ne,
        num_groups_g: groups_g.len(),
        num_groups_d: groups_d.len(),
        em_g,
        em_d,
        trellis_gu_bytes,
        suh_gu_bytes,
        svh_gu_bytes,
        pool_bytes_gu,
        trellis_dn_bytes,
        suh_dn_bytes,
        svh_dn_bytes,
        pool_bytes_dn,
        groups_g,
        groups_u,
        groups_d,
    })
}

/// Build an `StqMoeLayerPlan` directly from an already-opened `st::Store` using explicit `ModelCfg`.
pub fn moe_layer_plan_from_store_cfg(
    st: &crate::st::Store,
    pfx: &str,
    layer_idx: usize,
    is_mtp: bool,
    cfg: &crate::model_cfg::ModelCfg,
) -> Result<StqMoeLayerPlan, String> {
    assert_trellis_w15_digest();
    let mut headers = HashMap::new();
    for (k, ti) in &st.t {
        if !k.starts_with(pfx) {
            continue;
        }
        let file_len = st.maps[ti.file].len();
        if ti.end < ti.start || ti.end > file_len {
            return Err(format!(
                "{k}: invalid safetensors byte range [{}..{}] for file length {file_len}",
                ti.start, ti.end
            ));
        }
        let fname = st.shard_name(ti.file);
        headers.insert(
            k.clone(),
            HeaderTensor {
                file: fname,
                dtype: ti.dtype.clone(),
                shape: ti.shape.clone(),
                abs_off: ti.start as u64,
                bytes: (ti.end - ti.start) as u64,
            },
        );
    }
    build_moe_layer_plan_cfg(&headers, pfx, layer_idx, is_mtp, cfg)
}

/// Build an `StqMoeLayerPlan` directly from an already-opened `st::Store` using active process `ModelCfg`.
pub fn moe_layer_plan_from_store(
    st: &crate::st::Store,
    pfx: &str,
    layer_idx: usize,
    is_mtp: bool,
) -> Result<StqMoeLayerPlan, String> {
    moe_layer_plan_from_store_cfg(st, pfx, layer_idx, is_mtp, crate::model_cfg::global_cfg())
}

// ---------------------------------------------------------------------------
