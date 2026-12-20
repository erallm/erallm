//! Native `erallm-checkpoint` v1 **Checkpoint** configuration reader.
//!
//! `manifest.json` (validated fail-closed by [`erallm_format::open_checkpoint`]) is the only
//! metadata source: `architecture.topology` drives [`ModelConfig`], per-tensor `affine` descriptors
//! drive [`QuantHint`]s, `eos_token_ids` is the single authoritative stop list, and
//! `aux_containers.ple` locates the `Q4PLES1` PLE table. Directories carrying legacy metadata
//! (`config.json`, `model.safetensors.index.json`, `q4_ple_spec1.*`, including dangling symlinks)
//! are rejected instead of being reinterpreted.
//!
//! Every [`open_manifest`] / [`CheckpointConfig::open`] call validates from disk (no cache of
//! any kind). A Backend load opens the configuration once and passes the validated
//! [`CheckpointConfig`] explicitly to preflight and initialization.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use erallm_format::{AuxContainerSpec, Manifest, CODEC_AFFINE, CONTAINER_Q4PLES1};
use serde_json::{Map, Value};

use crate::{ModelConfig, Result, RuntimeError, MAX_MODEL_LAYERS};

/// Root **Manifest** file name inside every native **Checkpoint** directory.
pub const MANIFEST_FILE: &str = "manifest.json";
/// Logical `aux_containers` key of the `Q4PLES1` PLE table.
pub const PLE_AUX_KEY: &str = "ple";
/// Legacy metadata files that must not coexist with a native v1 **Manifest**.
pub const LEGACY_METADATA_FILES: [&str; 4] = [
    "config.json",
    "model.safetensors.index.json",
    "q4_ple_spec1.bin",
    "q4_ple_spec1.json",
];
/// Optional Hugging Face generation config whose EOS list must match `manifest.eos_token_ids`.
pub const GENERATION_CONFIG_FILE: &str = "generation_config.json";
/// Default PLE n-gram window / conv dilation when `architecture.topology.ngram_size` is absent.
pub const DEFAULT_NGRAM_SIZE: usize = 3;

/// Per-tensor affine quantization hint derived from a manifest `affine` **Encoded Tensor**.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantHint {
    /// Quantization bit width (`4` or `8`).
    pub bits: usize,
    /// Affine group size (`32`, `64`, or `128`).
    pub group_size: usize,
}

impl Default for QuantHint {
    fn default() -> Self {
        Self {
            bits: 8,
            group_size: 64,
        }
    }
}

/// Parsed **Manifest** metadata validated before any shard is mapped or any Backend is touched.
#[derive(Clone, Debug)]
pub struct CheckpointMeta {
    /// Validated architecture configuration.
    pub config: ModelConfig,
    /// PLE n-gram window / conv dilation (`3` for Qwen4).
    pub ngram_size: usize,
    /// Default affine quantization hint used for tensors without an `affine` descriptor.
    pub default_quant: QuantHint,
    /// Per-tensor affine quantization hints keyed by logical tensor name.
    pub quant_overrides: HashMap<String, QuantHint>,
}

/// Opened native v1 **Checkpoint** configuration (zero weight bytes read).
#[derive(Clone, Debug)]
pub struct CheckpointConfig {
    dir: PathBuf,
    manifest: Arc<Manifest>,
    document: Value,
    meta: CheckpointMeta,
    layer_is_linear: Vec<bool>,
    layer_has_ple: Vec<bool>,
    norm_topk_prob: bool,
    norm_zero_centred: bool,
    primary_eos_id: u32,
    ple_eos_token_id: Option<u32>,
    ple_path: Option<PathBuf>,
    shard_files: Vec<PathBuf>,
}

fn is_present_entry(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok()
}

/// **Architecture** identifiers the runtime can derive a [`ModelConfig`] for.
pub const RUNTIME_ARCHITECTURES: [&str; 2] = ["qwen4_moe", "qwen4_exp"];

/// Whether [`CheckpointConfig::open`] supports `architecture.id`.
pub fn is_runtime_architecture(id: &str) -> bool {
    RUNTIME_ARCHITECTURES.contains(&id)
}

/// Reject legacy metadata files and require `manifest.json` (fail-closed, zero fallbacks).
pub fn reject_legacy_layout(dir: &Path) -> Result<()> {
    if !dir.is_dir() {
        return Err(RuntimeError::Config(format!(
            "checkpoint directory {} does not exist",
            dir.display()
        )));
    }
    for legacy in LEGACY_METADATA_FILES {
        if is_present_entry(&dir.join(legacy)) {
            return Err(RuntimeError::Format(format!(
                "{}: legacy `{legacy}` is not part of erallm-checkpoint v1; repack the checkpoint \
                 so `{MANIFEST_FILE}` is the only metadata source",
                dir.display()
            )));
        }
    }
    match std::fs::symlink_metadata(dir.join(MANIFEST_FILE)) {
        Ok(m) if m.file_type().is_file() => {}
        Ok(_) => {
            return Err(RuntimeError::Format(format!(
                "{}: `{MANIFEST_FILE}` must be a regular file (symlinks are rejected)",
                dir.display()
            )));
        }
        Err(_) => {
            return Err(RuntimeError::Format(format!(
                "{}: missing `{MANIFEST_FILE}` (only native erallm-checkpoint v1 directories are supported)",
                dir.display()
            )));
        }
    }
    Ok(())
}

/// Read a regular (non-symlink) file at the **Checkpoint** root, or `None` when absent.
pub fn read_root_file(dir: &Path, name: &str) -> Result<Option<Vec<u8>>> {
    let path = dir.join(name);
    match std::fs::symlink_metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
        Ok(m) if !m.file_type().is_file() => Err(RuntimeError::Format(format!(
            "{}: `{name}` must be a regular file (symlinks are rejected)",
            dir.display()
        ))),
        Ok(_) => Ok(Some(std::fs::read(&path)?)),
    }
}

/// Open and validate a native **Manifest** from disk (full integrity checks on every call).
pub fn open_manifest(dir: &Path) -> Result<Arc<Manifest>> {
    reject_legacy_layout(dir)?;
    let canon = dir.canonicalize()?;
    Ok(Arc::new(erallm_format::open_checkpoint(&canon)?))
}

fn strict_u32(v: &Value, label: &str) -> Result<u32> {
    v.as_u64()
        .and_then(|x| u32::try_from(x).ok())
        .ok_or_else(|| RuntimeError::Format(format!("{label} must be a strict u32 integer")))
}

/// Single source of the PLE row-hash EOS id (mirrors the exporter's resolver).
///
/// `ple_eos_token_id` must be a strict u32. A legacy topology `eos_token_id` may be an integer or
/// a non-empty list (first entry). If both are present they must agree; a conflict fails closed.
pub fn resolve_ple_eos_token_id(topology: &BTreeMap<String, Value>) -> Result<Option<u32>> {
    let ple = match topology.get("ple_eos_token_id") {
        None | Some(Value::Null) => None,
        Some(v) => Some(strict_u32(v, "architecture.topology.ple_eos_token_id")?),
    };
    let text = match topology.get("eos_token_id") {
        None | Some(Value::Null) => None,
        Some(Value::Array(a)) => {
            let first = a.first().ok_or_else(|| {
                RuntimeError::Format("architecture.topology.eos_token_id list is empty".into())
            })?;
            Some(strict_u32(first, "architecture.topology.eos_token_id[0]")?)
        }
        Some(v) => Some(strict_u32(v, "architecture.topology.eos_token_id")?),
    };
    match (ple, text) {
        (Some(p), Some(t)) if p != t => Err(RuntimeError::Format(format!(
            "conflicting PLE EOS ids: ple_eos_token_id={p} != topology eos_token_id={t}"
        ))),
        (p, t) => Ok(p.or(t)),
    }
}

/// Resolve RMSNorm weight convention from `architecture.topology.norm_convention`.
///
/// Absent or `"plus_one_bf16"` (default v1) means weights store `bf16(1 + w)` (`false`);
/// `"zero_centred"` means weights store exact HF zero-centred `w` and runtimes add `1.0` in FP32
/// (`true`). Any other value fails closed.
pub fn resolve_norm_zero_centred(topology: &BTreeMap<String, Value>) -> Result<bool> {
    match topology.get("norm_convention") {
        None => Ok(false),
        Some(Value::String(s)) if s == "plus_one_bf16" => Ok(false),
        Some(Value::String(s)) if s == "zero_centred" => Ok(true),
        Some(other) => Err(RuntimeError::Format(format!(
            "unsupported architecture.topology.norm_convention: {other} (expected \"plus_one_bf16\" or \"zero_centred\")"
        ))),
    }
}

/// Check an optional root `generation_config.json` EOS list against `manifest.eos_token_ids`.
pub fn check_generation_config_eos(dir: &Path, manifest: &Manifest) -> Result<()> {
    let Some(bytes) = read_root_file(dir, GENERATION_CONFIG_FILE)? else {
        return Ok(());
    };
    let v: Value = serde_json::from_slice(&bytes).map_err(|e| {
        RuntimeError::Format(format!("{GENERATION_CONFIG_FILE}: invalid JSON: {e}"))
    })?;
    let ids: Vec<u32> = match v.get("eos_token_id") {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| strict_u32(x, "generation_config eos_token_id[]"))
            .collect::<Result<_>>()?,
        Some(x) => vec![strict_u32(x, "generation_config eos_token_id")?],
    };
    if ids != manifest.eos_token_ids {
        return Err(RuntimeError::Format(format!(
            "{GENERATION_CONFIG_FILE} eos_token_id {ids:?} != manifest eos_token_ids {:?}",
            manifest.eos_token_ids
        )));
    }
    Ok(())
}

/// Build the runtime text-configuration object from `architecture` (topology plus the
/// required `num_hidden_layers`, `hidden_size`, and `model_type` keys).
pub fn build_text_config(manifest: &Manifest) -> Result<Value> {
    let arch = &manifest.architecture;
    if arch.num_layers == 0 || arch.num_layers > MAX_MODEL_LAYERS {
        return Err(RuntimeError::Config(format!(
            "architecture.num_layers must be in 1..={MAX_MODEL_LAYERS}, got {}",
            arch.num_layers
        )));
    }
    let mut tc: Map<String, Value> = arch
        .topology
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for (key, val) in [
        ("num_hidden_layers", arch.num_layers),
        ("hidden_size", arch.hidden_size),
    ] {
        match tc.get(key).map(Value::as_u64) {
            None => {
                tc.insert(key.to_string(), Value::from(val));
            }
            Some(Some(v)) if usize::try_from(v).ok() == Some(val) => {}
            Some(_) => {
                return Err(RuntimeError::Config(format!(
                    "architecture.topology.{key} conflicts with architecture ({val})"
                )));
            }
        }
    }
    tc.entry("model_type".to_string())
        .or_insert_with(|| Value::from(arch.id.clone()));
    // Canonical PLE EOS: resolved once here so every Backend reads the same validated value.
    if let Some(eos) = resolve_ple_eos_token_id(&arch.topology)? {
        tc.insert("ple_eos_token_id".to_string(), Value::from(eos));
    }
    // Q4PLES1 geometry is fixed by the container; when the topology is silent, the declared
    // PLE container defines the PLE embedding width (an explicit conflicting value still fails).
    if let Some(aux) = manifest.aux_containers.get(PLE_AUX_KEY) {
        let dim = usize::from(aux.n_heads) * usize::from(aux.head_dim);
        tc.entry("ple_embed_dim".to_string())
            .or_insert_with(|| Value::from(dim));
    }
    Ok(Value::Object(tc))
}

/// Collect per-tensor affine quantization hints from the manifest's `affine` **Encoded Tensors**.
pub fn affine_hints(manifest: &Manifest) -> Result<HashMap<String, QuantHint>> {
    let mut out = HashMap::new();
    for (name, t) in &manifest.tensors {
        if t.codec != CODEC_AFFINE {
            continue;
        }
        let (Some(bits), Some(group_size)) = (t.bits, t.group_size) else {
            return Err(RuntimeError::Format(format!(
                "affine tensor `{name}` lacks bits/group_size"
            )));
        };
        out.insert(
            name.clone(),
            QuantHint {
                bits: usize::from(bits),
                group_size,
            },
        );
    }
    Ok(out)
}

/// `Q4PLES1` PLE table path declared by `aux_containers.ple` of the validated **Manifest** in `dir`
/// (`None` when the **Checkpoint** carries no PLE table).
pub fn manifest_ple_path(dir: &Path) -> Result<Option<PathBuf>> {
    let manifest = open_manifest(dir)?;
    Ok(manifest
        .aux_containers
        .get(PLE_AUX_KEY)
        .map(|aux| dir.join(&aux.file)))
}

/// Sorted, de-duplicated shard paths referenced by every manifest tensor (dense and ragged).
pub fn shard_files(dir: &Path, manifest: &Manifest) -> Vec<PathBuf> {
    let mut names = BTreeSet::new();
    for t in manifest.tensors.values() {
        if let Some(shard) = &t.shard {
            names.insert(shard.clone());
        }
        for g in t.groups.iter().flatten() {
            names.insert(g.shard.clone());
        }
    }
    names.into_iter().map(|n| dir.join(n)).collect()
}

fn quantization_object(default: QuantHint, hints: &HashMap<String, QuantHint>) -> Value {
    let mut q = Map::new();
    q.insert("bits".into(), Value::from(default.bits));
    q.insert("group_size".into(), Value::from(default.group_size));
    let mut names: Vec<&String> = hints.keys().collect();
    names.sort();
    for name in names {
        let h = hints[name];
        let mut o = Map::new();
        o.insert("bits".into(), Value::from(h.bits));
        o.insert("group_size".into(), Value::from(h.group_size));
        q.insert(name.clone(), Value::Object(o));
    }
    Value::Object(q)
}

fn check_layer_count_bounds(num_layers: usize, label: &str) -> Result<()> {
    if num_layers == 0 || num_layers > MAX_MODEL_LAYERS {
        return Err(RuntimeError::Config(format!(
            "num_layers={num_layers} out of range 1..={MAX_MODEL_LAYERS} ({label})"
        )));
    }
    Ok(())
}

pub(crate) fn try_reserve_layer_mask(len: usize, label: &str) -> Result<Vec<bool>> {
    let mut mask = Vec::new();
    mask.try_reserve_exact(len).map_err(|e| {
        RuntimeError::Config(format!("failed to allocate {label} for {len} layers: {e}"))
    })?;
    Ok(mask)
}

/// Parse `architecture.topology.layer_types` into a per-layer GDN mask (`true` =
/// `"linear_attention"`, `false` = `"full_attention"`).
///
/// Falls back to `!config.is_full_attn_layer(l)` only when `layer_types` is absent or `null`.
/// Rejects non-arrays, wrong lengths, non-string entries, and unknown layer type names.
pub fn parse_layer_is_linear(tc: &Value, config: &ModelConfig) -> Result<Vec<bool>> {
    let num_layers = config.num_layers;
    check_layer_count_bounds(num_layers, "layer_is_linear")?;
    if config.full_attn_interval == 0 {
        return Err(RuntimeError::Config(
            "full_attn_interval must be > 0".into(),
        ));
    }
    let arr = match tc.get("layer_types") {
        None | Some(Value::Null) => {
            let mut mask = try_reserve_layer_mask(num_layers, "layer_is_linear")?;
            for l in 0..num_layers {
                mask.push(!config.is_full_attn_layer(l));
            }
            return Ok(mask);
        }
        Some(Value::Array(arr)) => arr,
        Some(_) => {
            return Err(RuntimeError::Config(
                "architecture.topology.layer_types must be an array".into(),
            ));
        }
    };
    if arr.len() != num_layers {
        return Err(RuntimeError::Config(format!(
            "architecture.topology.layer_types length {} != num_layers {}",
            arr.len(),
            num_layers
        )));
    }
    let mut mask = try_reserve_layer_mask(num_layers, "layer_is_linear")?;
    for (idx, item) in arr.iter().enumerate() {
        let is_linear = match item.as_str() {
            Some("linear_attention") => true,
            Some("full_attention") => false,
            Some(other) => {
                return Err(RuntimeError::Config(format!(
                    "architecture.topology.layer_types[{idx}]='{other}' unsupported \
                     (expected \"linear_attention\" or \"full_attention\")"
                )));
            }
            None => {
                return Err(RuntimeError::Config(format!(
                    "architecture.topology.layer_types[{idx}] is not a string"
                )));
            }
        };
        mask.push(is_linear);
    }
    Ok(mask)
}

fn build_layer_has_ple_checked(
    num_layers: usize,
    ple_layer_ids: &[usize],
    explicit: bool,
) -> Result<Vec<bool>> {
    check_layer_count_bounds(num_layers, "ple_layer_mask")?;
    let mut layer_has_ple = try_reserve_layer_mask(num_layers, "ple_layer_mask")?;
    layer_has_ple.resize(num_layers, false);
    for (idx, &pid) in ple_layer_ids.iter().enumerate() {
        if (1..=num_layers).contains(&pid) {
            layer_has_ple[pid - 1] = true;
        } else if explicit {
            crate::config::check_ple_layer_id(idx, pid, num_layers)?;
        }
    }
    Ok(layer_has_ple)
}

#[cfg(test)]
pub(crate) fn build_layer_has_ple(config: &ModelConfig) -> Result<Vec<bool>> {
    build_layer_has_ple_checked(config.num_layers, &config.ple_layer_ids, false)
}

fn opt_u32(tc: &Value, key: &str) -> Result<Option<u32>> {
    match tc.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .map(Some)
            .ok_or_else(|| {
                RuntimeError::Config(format!("architecture.topology.{key} must be a u32"))
            }),
    }
}

fn ple_aux<'a>(
    manifest: &'a Manifest,
    config: &ModelConfig,
) -> Result<Option<&'a AuxContainerSpec>> {
    let Some(aux) = manifest.aux_containers.get(PLE_AUX_KEY) else {
        return Ok(None);
    };
    if aux.container != CONTAINER_Q4PLES1 {
        return Err(RuntimeError::Format(format!(
            "aux_containers.{PLE_AUX_KEY}: unsupported container `{}`",
            aux.container
        )));
    }
    if usize::from(aux.n_heads) != config.ple_heads
        || usize::from(aux.head_dim) != config.ple_head_dim
    {
        return Err(RuntimeError::Format(format!(
            "aux_containers.{PLE_AUX_KEY}: Q4PLES1 geometry ({}x{}) mismatches topology PLE ({}x{})",
            aux.n_heads, aux.head_dim, config.ple_heads, config.ple_head_dim
        )));
    }
    Ok(Some(aux))
}

impl CheckpointConfig {
    /// Open and validate a native v1 **Checkpoint** directory (zero weight bytes read).
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_with_meta_gate(dir, |_| Ok(()))
    }

    /// Open a **Checkpoint**, running `config_gate` on the parsed [`ModelConfig`] before deriving
    /// layer masks, PLE assets, or shard lists.
    pub fn open_with_config_gate<F>(dir: &Path, config_gate: F) -> Result<Self>
    where
        F: FnOnce(&ModelConfig) -> Result<()>,
    {
        Self::open_with_meta_gate(dir, |meta| config_gate(&meta.config))
    }

    /// Open a **Checkpoint**, running `meta_gate` on the parsed [`CheckpointMeta`] before deriving
    /// layer masks, PLE assets, or shard lists.
    pub fn open_with_meta_gate<F>(dir: &Path, meta_gate: F) -> Result<Self>
    where
        F: FnOnce(&CheckpointMeta) -> Result<()>,
    {
        Self::from_manifest_with_meta_gate(dir, open_manifest(dir)?, meta_gate)
    }

    /// Derive the configuration from a **Manifest** already validated by [`open_manifest`] for
    /// the same `dir` (no second integrity pass).
    pub fn from_manifest(dir: &Path, manifest: Arc<Manifest>) -> Result<Self> {
        Self::from_manifest_with_meta_gate(dir, manifest, |_| Ok(()))
    }

    fn from_manifest_with_meta_gate<F>(
        dir: &Path,
        manifest: Arc<Manifest>,
        meta_gate: F,
    ) -> Result<Self>
    where
        F: FnOnce(&CheckpointMeta) -> Result<()>,
    {
        check_generation_config_eos(dir, &manifest)?;
        let tc = build_text_config(&manifest)?;
        let config = ModelConfig::from_topology_json(&tc)?;
        let ngram_size = match tc.get("ngram_size") {
            None | Some(Value::Null) => DEFAULT_NGRAM_SIZE,
            Some(v) => v
                .as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .ok_or_else(|| {
                    RuntimeError::Config("architecture.topology.ngram_size must be a u64".into())
                })?,
        };
        let meta = CheckpointMeta {
            config,
            ngram_size,
            default_quant: QuantHint::default(),
            quant_overrides: affine_hints(&manifest)?,
        };
        meta_gate(&meta)?;

        let layer_is_linear = parse_layer_is_linear(&tc, &meta.config)?;
        let explicit_ple = tc.get("ple_layer_ids").is_some_and(|v| !v.is_null());
        let layer_has_ple = build_layer_has_ple_checked(
            meta.config.num_layers,
            &meta.config.ple_layer_ids,
            explicit_ple,
        )?;
        let norm_topk_prob = tc
            .get("norm_topk_prob")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let norm_zero_centred = resolve_norm_zero_centred(&manifest.architecture.topology)?;
        let ple_path = ple_aux(&manifest, &meta.config)?.map(|a| dir.join(&a.file));
        let ple_eos = opt_u32(&tc, "ple_eos_token_id")?;
        let primary_eos_id = match (ple_eos, manifest.eos_token_ids.last().copied()) {
            (Some(id), _) | (None, Some(id)) => id,
            (None, None) => {
                return Err(RuntimeError::Format(
                    "manifest eos_token_ids is empty".into(),
                ));
            }
        };
        if let Some(id) = ple_eos {
            if usize::try_from(id).map_or(true, |id| id >= meta.config.vocab) {
                return Err(RuntimeError::Format(format!(
                    "PLE EOS id {id} >= vocab {}",
                    meta.config.vocab
                )));
            }
        }
        let declares_ple = explicit_ple && layer_has_ple.iter().any(|&b| b);
        if declares_ple && ple_eos.is_none() {
            return Err(RuntimeError::Format(
                "architecture.topology.ple_eos_token_id is required when ple_layer_ids is non-empty"
                    .into(),
            ));
        }
        if ple_path.is_none() && declares_ple {
            return Err(RuntimeError::Format(format!(
                "topology declares ple_layer_ids but aux_containers.{PLE_AUX_KEY} is missing"
            )));
        }
        let shard_files = shard_files(dir, &manifest);
        let document = Value::Object(Map::from_iter([
            (
                "model_type".to_string(),
                Value::from(manifest.architecture.id.clone()),
            ),
            ("text_config".to_string(), tc),
            (
                "quantization".to_string(),
                quantization_object(meta.default_quant, &meta.quant_overrides),
            ),
        ]));
        Ok(Self {
            dir: dir.to_path_buf(),
            manifest,
            document,
            meta,
            layer_is_linear,
            layer_has_ple,
            norm_topk_prob,
            norm_zero_centred,
            primary_eos_id,
            ple_eos_token_id: ple_eos,
            ple_path,
            shard_files,
        })
    }

    /// Root **Checkpoint** directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Validated native **Manifest**.
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Shared handle to the validated **Manifest**, for passing it on without a by-path reopen.
    pub fn shared_manifest(&self) -> &Arc<Manifest> {
        &self.manifest
    }

    /// Runtime configuration document `{model_type, text_config, quantization}` derived solely
    /// from the **Manifest** (consumed by Backend-internal parsers).
    pub fn document(&self) -> &Value {
        &self.document
    }

    /// Runtime text-configuration object (`architecture.topology` plus layer count and width).
    pub fn text_config(&self) -> &Value {
        &self.document["text_config"]
    }

    /// Parsed gate snapshot (configuration, PLE window, and quantization hints).
    pub fn meta(&self) -> &CheckpointMeta {
        &self.meta
    }

    /// Validated architecture configuration.
    pub fn config(&self) -> &ModelConfig {
        &self.meta.config
    }

    /// Whether RMSNorm plus-one tensors are stored zero-centred (`true`) instead of folded `bf16(1 + w)`.
    pub fn norm_zero_centred(&self) -> bool {
        self.norm_zero_centred
    }

    /// Per-layer GDN mask (`true` = GDN linear attention, `false` = QSA full attention).
    pub fn layer_is_linear(&self) -> &[bool] {
        &self.layer_is_linear
    }

    /// Per-layer PLE injection mask (0-based layer index).
    pub fn layer_has_ple(&self) -> &[bool] {
        &self.layer_has_ple
    }

    /// Whether MoE router top-K probabilities are renormalized to sum to 1.0.
    pub fn norm_topk_prob(&self) -> bool {
        self.norm_topk_prob
    }

    /// PLE n-gram window / conv dilation.
    pub fn ngram_size(&self) -> usize {
        self.meta.ngram_size
    }

    /// Single authoritative generation stop token IDs (`manifest.eos_token_ids`).
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.manifest.eos_token_ids
    }

    /// EOS token ID used for PLE n-gram sequence resets: `topology.ple_eos_token_id` when
    /// declared, otherwise the last `manifest.eos_token_ids` entry (fallback semantics). Backends
    /// that hash PLE rows must use the strict [`Self::ple_eos_token_id`] instead.
    pub fn primary_eos_id(&self) -> u32 {
        self.primary_eos_id
    }

    /// Resolved PLE row-hash EOS id ([`resolve_ple_eos_token_id`]); Backends that hash PLE rows
    /// require it and never fall back to the generation stop list.
    pub fn ple_eos_token_id(&self) -> Result<u32> {
        self.ple_eos_token_id.ok_or_else(|| {
            RuntimeError::Format(
                "PLE checkpoint needs architecture.topology.ple_eos_token_id (or a consistent legacy eos_token_id)"
                    .into(),
            )
        })
    }

    /// Default affine quantization hint.
    pub fn default_quant(&self) -> QuantHint {
        self.meta.default_quant
    }

    /// Per-tensor affine quantization hints.
    pub fn quant_overrides(&self) -> &HashMap<String, QuantHint> {
        &self.meta.quant_overrides
    }

    /// Affine quantization hint for a logical tensor name.
    pub fn quant_hint(&self, base: &str) -> QuantHint {
        self.meta
            .quant_overrides
            .get(base)
            .copied()
            .unwrap_or(self.meta.default_quant)
    }

    /// `Q4PLES1` PLE table path declared in `aux_containers.ple`, if any.
    pub fn ple_path(&self) -> Option<&Path> {
        self.ple_path.as_deref()
    }

    /// `aux_containers.ple` descriptor, if any.
    pub fn ple_aux(&self) -> Option<&AuxContainerSpec> {
        self.manifest.aux_containers.get(PLE_AUX_KEY)
    }

    /// Sorted, de-duplicated Safetensors shard paths referenced by the **Manifest**.
    pub fn shard_files(&self) -> &[PathBuf] {
        &self.shard_files
    }
}

/// Safetensors key of the optional PLE `weight_scale` scalar for 0-based layer `layer_idx`.
pub fn ple_weight_scale_key(layer_idx: usize) -> String {
    format!(
        "language_model.model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.weight_scale"
    )
}

/// Reconcile the `Q4PLES1` header `weight_scale` with an optional Safetensors scalar
/// (`(dtype, bytes)`, BF16 or F32). Both sources must agree bit-exactly in `f32`; the header value
/// is returned so every Backend uses one authority.
pub fn reconcile_ple_weight_scale(header: f32, tensor: Option<(&str, &[u8])>) -> Result<f32> {
    let Some((dtype, bytes)) = tensor else {
        return Ok(header);
    };
    let value = match (dtype, bytes) {
        ("BF16", [a, b]) => f32::from_bits(u32::from(u16::from_le_bytes([*a, *b])) << 16),
        ("F32", [a, b, c, d]) => f32::from_le_bytes([*a, *b, *c, *d]),
        _ => {
            return Err(RuntimeError::Format(format!(
                "PLE weight_scale tensor must be one BF16 or F32 scalar (got {dtype}, {} bytes)",
                bytes.len()
            )));
        }
    };
    if value.to_bits() != header.to_bits() {
        return Err(RuntimeError::Format(format!(
            "PLE weight_scale mismatch: Safetensors {value} != Q4PLES1 header {header}"
        )));
    }
    Ok(header)
}

/// Reconcile the Q4PLES1 header `weight_scale` with the Safetensors scalar of **every** enabled
/// PLE layer (`layer_has_ple`, independent of `ple_layer_ids` order). `scalar(key)` returns the
/// `(dtype, bytes)` of a present tensor.
pub fn reconcile_ple_weight_scales<'a, F>(
    layer_has_ple: &[bool],
    header: f32,
    mut scalar: F,
) -> Result<f32>
where
    F: FnMut(&str) -> Option<(&'a str, &'a [u8])>,
{
    for (layer, _) in layer_has_ple.iter().enumerate().filter(|(_, &on)| on) {
        let key = ple_weight_scale_key(layer);
        reconcile_ple_weight_scale(header, scalar(&key))
            .map_err(|e| RuntimeError::Format(format!("layer {layer} `{key}`: {e}")))?;
    }
    Ok(header)
}
