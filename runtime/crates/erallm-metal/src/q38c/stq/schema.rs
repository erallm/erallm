use super::*;

// Header-only safetensors directory scanner (`StqModelSchema::from_dir`)
// ---------------------------------------------------------------------------

/// Strictly implemented trellis-w15 Metal kernel rate tiers (`stq_kern::STQ_RATES`).
pub const STQ_SUPPORTED_RATES: [usize; 9] = [32, 42, 48, 52, 56, 64, 72, 80, 96];

/// Fixed routed MoE tile dimensions assumed by `k_stq_egu_rag<160, 40>` and `k_stq_edn_rag<40, 160>`.
pub const MOE_GU_IN_TILES: usize = 160;
pub const MOE_GU_OUT_TILES: usize = 40;
pub const MOE_DN_IN_TILES: usize = 40;
pub const MOE_DN_OUT_TILES: usize = 160;

pub fn is_supported_stq_rate(rate_n: usize) -> bool {
    STQ_SUPPORTED_RATES.contains(&rate_n)
}

/// Expected `(K, N)` dimensions for known Qwen3.8 / Qwen4-35B dense STQ projections.
/// Explicitly separates `index_qk_proj` (`(idx_nh + idx_kvh) * idx_hd = 640`) from
/// `shared_expert.{gate,up}_proj` (`sh_inter = 512` on 35B vs `640` on 125B).
pub fn expected_dense_stq_kn_cfg(
    base: &str,
    cfg: &crate::model_cfg::ModelCfg,
) -> Option<(usize, usize)> {
    if base == "language_model.lm_head" {
        return Some((cfg.d, cfg.vocab));
    }
    if base.ends_with(".linear_attn.in_proj_qkv") {
        Some((cfg.d, cfg.gdn_ch()))
    } else if base.ends_with(".linear_attn.in_proj_z") {
        Some((cfg.d, cfg.gdn_vd()))
    } else if base.ends_with(".linear_attn.out_proj") {
        Some((cfg.gdn_vd(), cfg.d))
    } else if base.ends_with(".self_attn.o_proj") {
        Some((cfg.qsa_out_dim(), cfg.d))
    } else if base.ends_with(".self_attn.q_proj") {
        Some((cfg.d, cfg.qsa_qrows()))
    } else if base.ends_with(".self_attn.k_proj") || base.ends_with(".self_attn.v_proj") {
        Some((cfg.d, cfg.qsa_kvrows()))
    } else if base.ends_with(".self_attn.indexer.index_qk_proj") {
        Some((cfg.d, cfg.idx_qk_out()))
    } else if base.ends_with(".mlp.shared_expert.gate_proj")
        || base.ends_with(".mlp.shared_expert.up_proj")
    {
        Some((cfg.d, cfg.sh_inter))
    } else if base.ends_with(".mlp.shared_expert.down_proj") {
        Some((cfg.sh_inter, cfg.d))
    } else {
        None
    }
}

/// Legacy 125B default wrapper for `expected_dense_stq_kn_cfg`.
pub fn expected_dense_stq_kn(base: &str) -> Option<(usize, usize)> {
    expected_dense_stq_kn_cfg(base, &crate::model_cfg::ModelCfg::qwen38_125b())
}

/// Validate a dense STQ tensor triple (`trellis`, `suh`, `svh`) for implemented rate tier, tile shape,
/// expected `(k, n)`, and exact safetensors byte lengths. Returns `(in_tiles, out_tiles, k, n, rate_n)`.
#[allow(clippy::too_many_arguments)]
pub fn validate_dense_stq_tensor(
    base: &str,
    tr_dtype: &str,
    tr_shape: &[usize],
    tr_bytes: u64,
    suh_dtype: &str,
    suh_shape: &[usize],
    suh_bytes: u64,
    svh_dtype: &str,
    svh_shape: &[usize],
    svh_bytes: u64,
    expected_kn: Option<(usize, usize)>,
    require_k6: bool,
) -> Result<(usize, usize, usize, usize, usize), String> {
    if tr_dtype != "U16" || tr_shape.len() != 3 {
        return Err(format!(
            "{base}.trellis: expected U16 rank-3 dense trellis, got {tr_dtype} {tr_shape:?}"
        ));
    }
    let (in_tiles, out_tiles, rate_n) = (tr_shape[0], tr_shape[1], tr_shape[2]);
    if !is_supported_stq_rate(rate_n) || trellis_w15_pair(rate_n).is_none() {
        return Err(format!(
            "{base}.trellis: unsupported STQ rate_n={rate_n} (implemented: {STQ_SUPPORTED_RATES:?})"
        ));
    }
    if require_k6 && rate_n != 96 {
        return Err(format!(
            "{base}.trellis: dense STQ kernel requires K6 rate_n=96, got {rate_n}"
        ));
    }
    if in_tiles == 0 || out_tiles == 0 || in_tiles % 8 != 0 || out_tiles % 8 != 0 {
        return Err(format!(
            "{base}.trellis: invalid tile shape [{in_tiles}, {out_tiles}] (must be non-zero multiples of 8 tiles = 128 dims)"
        ));
    }
    let k = in_tiles
        .checked_mul(16)
        .ok_or_else(|| format!("{base}.trellis: in_tiles overflow"))?;
    let n = out_tiles
        .checked_mul(16)
        .ok_or_else(|| format!("{base}.trellis: out_tiles overflow"))?;
    if let Some((ek, en)) = expected_kn {
        if (k, n) != (ek, en) {
            return Err(format!(
                "{base}.trellis: tile dimensions (k={k}, n={n}, it={in_tiles}, ot={out_tiles}) != expected (k={ek}, n={en})"
            ));
        }
    }
    if suh_dtype != "F16" || suh_shape != [k] {
        return Err(format!(
            "{base}.suh: expected F16 [{k}], got {suh_dtype} {suh_shape:?}"
        ));
    }
    if svh_dtype != "F16" || svh_shape != [n] {
        return Err(format!(
            "{base}.svh: expected F16 [{n}], got {svh_dtype} {svh_shape:?}"
        ));
    }
    let expect_tr = (in_tiles as u64)
        .checked_mul(out_tiles as u64)
        .and_then(|v| v.checked_mul(rate_n as u64))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| format!("{base}.trellis: byte length overflow"))?;
    if tr_bytes != expect_tr {
        return Err(format!(
            "{base}.trellis: payload byte length {tr_bytes} != expected {expect_tr} for shape {tr_shape:?}"
        ));
    }
    let expect_suh = (k as u64)
        .checked_mul(2)
        .ok_or_else(|| format!("{base}.suh: byte length overflow"))?;
    if suh_bytes != expect_suh {
        return Err(format!(
            "{base}.suh: payload byte length {suh_bytes} != expected {expect_suh} for shape {suh_shape:?}"
        ));
    }
    let expect_svh = (n as u64)
        .checked_mul(2)
        .ok_or_else(|| format!("{base}.svh: byte length overflow"))?;
    if svh_bytes != expect_svh {
        return Err(format!(
            "{base}.svh: payload byte length {svh_bytes} != expected {expect_svh} for shape {svh_shape:?}"
        ));
    }
    Ok((in_tiles, out_tiles, k, n, rate_n))
}

#[derive(Clone, Debug)]
pub(super) struct HeaderTensor {
    pub(super) file: String,
    pub(super) dtype: String,
    pub(super) shape: Vec<usize>,
    pub(super) abs_off: u64,
    pub(super) bytes: u64,
}

pub(super) fn scan_safetensors_headers(
    dir: &Path,
) -> Result<HashMap<String, HeaderTensor>, String> {
    let manifest = erallm_runtime::checkpoint::open_manifest(dir)
        .map_err(|e| format!("manifest {}: {e}", dir.display()))?;
    let files: Vec<String> = erallm_runtime::checkpoint::shard_files(dir, &manifest)
        .iter()
        .filter_map(|p| p.strip_prefix(dir).ok()?.to_str().map(String::from))
        .collect();

    scan_safetensors_header_files(dir, files)
}

/// Scan the safetensors headers of explicit shard `files` (relative to `dir`).
pub(super) fn scan_safetensors_header_files(
    dir: &Path,
    files: Vec<String>,
) -> Result<HashMap<String, HeaderTensor>, String> {
    let mut map = HashMap::new();
    for fname in files {
        let fpath = dir.join(&fname);
        let mut f = File::open(&fpath).map_err(|e| format!("open {fname}: {e}"))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("stat {fname}: {e}"))?
            .len();
        let mut lb = [0u8; 8];
        f.read_exact(&mut lb)
            .map_err(|e| format!("{fname} header len: {e}"))?;
        let hlen = u64::from_le_bytes(lb);
        let base = 8u64
            .checked_add(hlen)
            .ok_or_else(|| format!("{fname}: header length overflow"))?;
        if base > file_len {
            return Err(format!(
                "{fname}: header end {base} exceeds file length {file_len}"
            ));
        }
        let mut hb = vec![0u8; hlen as usize];
        f.read_exact(&mut hb)
            .map_err(|e| format!("{fname} header json: {e}"))?;
        let h: serde_json::Value =
            serde_json::from_slice(&hb).map_err(|e| format!("{fname} parse json: {e}"))?;
        for (k, v) in h
            .as_object()
            .ok_or_else(|| format!("{fname}: header not object"))?
        {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"]
                .as_str()
                .ok_or_else(|| format!("{k}: dtype"))?
                .to_string();
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .ok_or_else(|| format!("{k}: shape"))?
                .iter()
                .map(|x| {
                    x.as_u64()
                        .ok_or_else(|| format!("{k}: non-u64 shape dim"))
                        .map(|u| u as usize)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let o0 = v["data_offsets"][0]
                .as_u64()
                .ok_or_else(|| format!("{k}: o0"))?;
            let o1 = v["data_offsets"][1]
                .as_u64()
                .ok_or_else(|| format!("{k}: o1"))?;
            if o1 < o0 {
                return Err(format!(
                    "{k}: inverted data_offsets [{o0}, {o1}] in {fname}"
                ));
            }
            let abs_off = base
                .checked_add(o0)
                .ok_or_else(|| format!("{k}: offset overflow in {fname}"))?;
            let abs_end = base
                .checked_add(o1)
                .ok_or_else(|| format!("{k}: end offset overflow in {fname}"))?;
            if abs_end > file_len {
                return Err(format!(
                    "{k}: truncated payload end {abs_end} exceeds file length {file_len} in {fname}"
                ));
            }
            map.insert(
                k.clone(),
                HeaderTensor {
                    file: fname.clone(),
                    dtype,
                    shape,
                    abs_off,
                    bytes: o1 - o0,
                },
            );
        }
    }
    Ok(map)
}

/// Complete pure-CPU schema for an STQ checkpoint (`sushi_stq_4bpw`, `arm3b`, `q4_35b`, etc.).
#[derive(Clone, Debug)]
pub struct StqModelSchema {
    pub dir: PathBuf,
    pub model_cfg: crate::model_cfg::ModelCfg,
    pub num_layers: usize,
    pub rope: RopeConfig,
    pub dense_trunk: BTreeMap<String, StqTensorMeta>,
    pub lm_head: Option<StqTensorMeta>,
    pub index_qk_proj: Vec<(usize, StqTensorMeta)>,
    pub layers: Vec<StqMoeLayerPlan>,
    pub mtp_moe: Option<StqMoeLayerPlan>,
    pub affine_default_gs: usize,
    pub affine_overrides_gs: BTreeMap<String, usize>,
    pub affine_tensors: BTreeMap<String, AffineTensorMeta>,
    pub q4ples1: Option<Q4Ples1Header>,
}

impl StqModelSchema {
    /// Scan the native v1 **Manifest**, safetensors headers, and the `Q4PLES1` header without Metal or loading weights.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        assert_trellis_w15_digest();
        let ckpt = erallm_runtime::CheckpointConfig::open(dir)
            .map_err(|e| format!("checkpoint {}: {e}", dir.display()))?;
        // Manifest codec declarations are validated by `erallm_format::open_checkpoint`.
        let cfg = ckpt.document().clone();

        let model_cfg = crate::model_cfg::ModelCfg::from_topology_json(&cfg)?;
        let rope = model_cfg.rope.clone();
        let num_layers = model_cfg.nl;

        // Affine quantization defaults and per-tensor gs overrides (derived from the manifest).
        let qcfg = cfg.get("quantization");
        let affine_default_gs = qcfg
            .and_then(|q| q.get("group_size"))
            .and_then(|v| v.as_u64())
            .unwrap_or(64) as usize;
        let mut affine_overrides_gs = BTreeMap::new();
        if let Some(obj) = qcfg.and_then(|q| q.as_object()) {
            for (k, v) in obj {
                if let Some(gs) = v
                    .as_object()
                    .and_then(|o| o.get("group_size"))
                    .and_then(|g| g.as_u64())
                {
                    affine_overrides_gs.insert(k.clone(), gs as usize);
                }
            }
        }

        let headers = scan_safetensors_headers(dir)?;

        // Collect all dense STQ tensors (2D tile trellis: shape [in_tiles, out_tiles, rate_n]).
        let mut dense_trunk = BTreeMap::new();
        let mut lm_head = None;
        let mut index_qk_proj = Vec::new();
        for (k, ht) in &headers {
            let Some(base) = k.strip_suffix(".trellis") else {
                continue;
            };
            if base.contains("switch_mlp") {
                continue;
            }
            let suh_name = format!("{base}.suh");
            let svh_name = format!("{base}.svh");
            let suh = headers
                .get(&suh_name)
                .ok_or_else(|| format!("missing {suh_name}"))?;
            let svh = headers
                .get(&svh_name)
                .ok_or_else(|| format!("missing {svh_name}"))?;
            let (in_tiles, out_tiles, in_dim, out_dim, rate_n) = validate_dense_stq_tensor(
                base,
                &ht.dtype,
                &ht.shape,
                ht.bytes,
                &suh.dtype,
                &suh.shape,
                suh.bytes,
                &svh.dtype,
                &svh.shape,
                svh.bytes,
                expected_dense_stq_kn_cfg(base, &model_cfg),
                false,
            )?;
            let meta = StqTensorMeta {
                name: base.to_string(),
                k: in_dim,
                n: out_dim,
                rate_n,
                in_tiles,
                out_tiles,
                trellis_name: k.clone(),
                trellis_file: ht.file.clone(),
                trellis_off: ht.abs_off,
                trellis_bytes: ht.bytes,
                suh_name,
                suh_file: suh.file.clone(),
                suh_off: suh.abs_off,
                suh_bytes: suh.bytes,
                svh_name,
                svh_file: svh.file.clone(),
                svh_off: svh.abs_off,
                svh_bytes: svh.bytes,
            };
            if base == "language_model.lm_head" {
                lm_head = Some(meta);
            } else {
                if let Some(rest) = base.strip_prefix("language_model.model.layers.") {
                    if let Some((l_str, tail)) = rest.split_once('.') {
                        if tail == "self_attn.indexer.index_qk_proj" {
                            if let Ok(li) = l_str.parse::<usize>() {
                                index_qk_proj.push((li, meta.clone()));
                            }
                        }
                    }
                }
                dense_trunk.insert(base.to_string(), meta);
            }
        }
        index_qk_proj.sort_by_key(|(li, _)| *li);

        // Parse main MoE layers with separate em_g[ne] and em_d[ne] + contiguous byte-pool layout plan.
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let pfx = format!("language_model.model.layers.{l}.mlp.switch_mlp.");
            layers.push(build_moe_layer_plan_cfg(
                &headers, &pfx, l, false, &model_cfg,
            )?);
        }

        // Parse MTP layer 0 routed MoE (ungrouped K4 experts or grouped).
        let mtp_pfx = "language_model.mtp.layers.0.mlp.switch_mlp.";
        let mtp_moe = if headers
            .keys()
            .any(|k| k.starts_with(mtp_pfx) && k.ends_with(".trellis"))
        {
            Some(build_moe_layer_plan_cfg(
                &headers, mtp_pfx, 0, true, &model_cfg,
            )?)
        } else {
            None
        };

        // Parse & cross-validate all affine quantized tensors (gs in {64, 128}).
        let mut affine_tensors = BTreeMap::new();
        for (k, sc) in &headers {
            let Some(base) = k.strip_suffix(".scales") else {
                continue;
            };
            let wk = format!("{base}.weight");
            let w = headers
                .get(&wk)
                .ok_or_else(|| format!("missing {wk} for {k}"))?;
            let wc = *w.shape.last().ok_or_else(|| format!("{wk}: empty shape"))?;
            let ng = *sc.shape.last().ok_or_else(|| format!("{k}: empty shape"))?;
            let n: usize = w.shape[..w.shape.len() - 1]
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
                .ok_or_else(|| format!("{wk}: shape product overflow"))?;
            let cfg_gs = affine_overrides_gs
                .get(base)
                .copied()
                .unwrap_or(affine_default_gs);
            let (gs, bits) = crate::st::infer_affine_gs_bits(wc, ng, Some(cfg_gs))
                .ok_or_else(|| format!("{base}: cannot infer affine (gs, bits) from wc={wc}, ng={ng}, cfg_gs={cfg_gs}"))?;
            if let Some(&ov_gs) = affine_overrides_gs.get(base) {
                if gs != ov_gs {
                    return Err(format!(
                        "{base}: derived gs={gs} != config override gs={ov_gs}"
                    ));
                }
            }
            let k_dim = ng
                .checked_mul(gs)
                .ok_or_else(|| format!("{base}: affine k overflow (ng={ng}, gs={gs})"))?;
            affine_tensors.insert(
                base.to_string(),
                AffineTensorMeta {
                    name: base.to_string(),
                    n,
                    k: k_dim,
                    bits,
                    gs,
                },
            );
        }

        // Native v1 `Q4PLES1` header (`aux_containers.ple`).
        let q4ples1 = match ckpt.ple_path() {
            Some(sp_path) => Some(Q4Ples1Header::read_header(sp_path)?),
            None => None,
        };

        Ok(StqModelSchema {
            dir: dir.to_path_buf(),
            model_cfg,
            num_layers,
            rope,
            dense_trunk,
            lm_head,
            index_qk_proj,
            layers,
            mtp_moe,
            affine_default_gs,
            affine_overrides_gs,
            affine_tensors,
            q4ples1,
        })
    }

    /// Histogram of MoE group counts across the 48 main layers (e.g. `{2: 48}` or `{2: 1, 3: 2, 4: 40, 5: 5}`).
    pub fn group_count_hist(&self) -> BTreeMap<usize, usize> {
        let mut h = BTreeMap::new();
        for l in &self.layers {
            *h.entry(l.num_groups_g).or_insert(0) += 1;
        }
        h
    }
}
