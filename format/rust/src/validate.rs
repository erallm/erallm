//! Fail-closed validation for native `erallm-checkpoint` v1 **Manifest** invariants.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::path_safety::validate_safe_relative_file;
use crate::q4ples1::{validate_q4ples1_file, AuxContainerSpec, CONTAINER_Q4PLES1};
use crate::safetensors_check::{
    reject_legacy_in_value, reject_legacy_name, validate_checkpoint_dir_layout,
    validate_generation_config_eos, validate_safetensors_shards,
};
use crate::{
    trellis_w15_pair, verify_builtin_trellis_w15, ArchitectureSpec, CodecDeclaration,
    EncodedTensorSpec, FormatError, Manifest, RaggedGroupSpec, Result, CHECKPOINT_FORMAT_ID,
    CHECKPOINT_FORMAT_VERSION, CODEBOOK_DIGEST_PREFIX, CODEC_AFFINE, CODEC_RAW, CODEC_TRELLIS_W15,
    MAX_RAGGED_GROUPS,
};

const ALLOWED_RAW_DTYPES: &[&str] = &["BF16", "F16", "I64", "U16", "U32"];
const ALLOWED_AFFINE_BITS: &[u8] = &[4, 8];
const ALLOWED_AFFINE_GROUP_SIZES: &[usize] = &[32, 64, 128];

fn validate_non_empty_shard(dir: &Path, shard: &str, label: &str) -> Result<()> {
    reject_legacy_name(shard, label)?;
    let path = validate_safe_relative_file(dir, shard, label)?;
    if fs::metadata(&path)?.len() == 0 {
        return Err(FormatError::Contract(format!(
            "{label}: shard `{shard}` must not be empty (0 bytes)"
        )));
    }
    Ok(())
}

/// Validate a parsed **Manifest** against contract invariants, shards, and aux containers.
pub fn validate_manifest(manifest: &Manifest, dir: &Path) -> Result<()> {
    validate_checkpoint_dir_layout(dir)?;
    if manifest.format != CHECKPOINT_FORMAT_ID {
        return Err(FormatError::Contract(format!(
            "unsupported format `{}` (expected `{CHECKPOINT_FORMAT_ID}`)",
            manifest.format
        )));
    }
    if manifest.format_version != CHECKPOINT_FORMAT_VERSION {
        return Err(FormatError::Contract(format!(
            "unsupported format_version {} (expected {CHECKPOINT_FORMAT_VERSION})",
            manifest.format_version
        )));
    }
    if manifest.eos_token_ids.is_empty() {
        return Err(FormatError::Contract(
            "eos_token_ids must not be empty".to_string(),
        ));
    }
    validate_generation_config_eos(dir, &manifest.eos_token_ids)?;

    let (num_experts, has_ple_layers) = validate_architecture(&manifest.architecture)?;
    validate_codecs(&manifest.codecs)?;
    validate_tensors(&manifest.tensors, &manifest.codecs, num_experts, dir)?;
    validate_ragged_gate_up_pairs(&manifest.tensors)?;
    validate_aux_containers(
        &manifest.aux_containers,
        &manifest.codecs,
        has_ple_layers,
        dir,
    )?;
    validate_safetensors_shards(manifest, dir)?;
    Ok(())
}

fn validate_architecture(arch: &ArchitectureSpec) -> Result<(Option<usize>, bool)> {
    if arch.id.trim().is_empty() {
        return Err(FormatError::Contract(
            "architecture.id must not be empty".to_string(),
        ));
    }
    reject_legacy_name(&arch.id, "architecture.id")?;
    for (k, v) in &arch.topology {
        reject_legacy_name(k, "architecture.topology key")?;
        reject_legacy_in_value(v, &format!("architecture.topology.{k}"))?;
    }
    if arch.num_layers == 0 || arch.hidden_size == 0 {
        return Err(FormatError::Contract(format!(
            "architecture num_layers ({}) and hidden_size ({}) must be positive",
            arch.num_layers, arch.hidden_size
        )));
    }
    let mut has_ple_layers = false;
    if let Some(raw_ple) = arch.topology.get("ple_layer_ids") {
        if !raw_ple.is_null() {
            let Some(arr) = raw_ple.as_array() else {
                return Err(FormatError::Contract(
                    "architecture.topology.ple_layer_ids must be an array".to_string(),
                ));
            };
            for (idx, entry) in arr.iter().enumerate() {
                let pid = entry
                    .as_u64()
                    .and_then(|x| usize::try_from(x).ok())
                    .ok_or_else(|| {
                        FormatError::Contract(format!(
                            "architecture.topology.ple_layer_ids[{idx}] must be an integer, got {entry}"
                        ))
                    })?;
                if pid < 1 || pid > arch.num_layers {
                    return Err(FormatError::Contract(format!(
                        "architecture.topology.ple_layer_ids[{idx}]={pid} out of 1-based range 1..={}",
                        arch.num_layers
                    )));
                }
            }
            has_ple_layers = !arr.is_empty();
        }
    }
    if let Some(raw_eos) = arch.topology.get("ple_eos_token_id") {
        let valid = raw_eos
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .is_some();
        if !valid {
            return Err(FormatError::Contract(format!(
                "architecture.topology.ple_eos_token_id must be a strict u32 integer, got {raw_eos}"
            )));
        }
    } else if has_ple_layers {
        return Err(FormatError::Contract(
            "architecture.topology.ple_eos_token_id is required when ple_layer_ids is non-empty"
                .to_string(),
        ));
    }
    if let Some(raw_nc) = arch.topology.get("norm_convention") {
        match raw_nc.as_str() {
            Some("plus_one_bf16" | "zero_centred") => {}
            _ => {
                return Err(FormatError::Contract(format!(
                    "unsupported architecture.topology.norm_convention: {raw_nc} (expected \"plus_one_bf16\" or \"zero_centred\")"
                )));
            }
        }
    }
    let Some(raw_experts) = arch.topology.get("num_experts") else {
        return Ok((None, has_ple_layers));
    };
    let n = raw_experts.as_u64().ok_or_else(|| {
        FormatError::Contract(format!(
            "architecture.topology.num_experts must be a positive integer, got {raw_experts}"
        ))
    })?;
    let n_usize = usize::try_from(n).map_err(|_| {
        FormatError::Contract(format!("architecture.topology.num_experts overflow: {n}"))
    })?;
    if n_usize == 0 {
        return Err(FormatError::Contract(
            "architecture.topology.num_experts must be positive".to_string(),
        ));
    }
    Ok((Some(n_usize), has_ple_layers))
}

fn validate_codecs(codecs: &BTreeMap<String, CodecDeclaration>) -> Result<()> {
    for (codec_id, decl) in codecs {
        match codec_id.as_str() {
            CODEC_TRELLIS_W15 => {
                let builtin = verify_builtin_trellis_w15()?;
                match (
                    decl.codebook_digest.as_deref(),
                    decl.digest_prefix.as_deref(),
                ) {
                    (Some(digest), Some(prefix))
                        if digest == builtin && prefix == CODEBOOK_DIGEST_PREFIX => {}
                    (got_d, got_p) => {
                        return Err(FormatError::Contract(format!(
                            "manifest trellis-w15 digest mismatch: got {got_d:?}/{got_p:?}"
                        )));
                    }
                }
            }
            CODEC_AFFINE | CODEC_RAW => {
                if decl.codebook_digest.is_some() || decl.digest_prefix.is_some() {
                    return Err(FormatError::Contract(format!(
                        "codec `{codec_id}` does not accept codebook_digest or digest_prefix"
                    )));
                }
            }
            other => {
                return Err(FormatError::Contract(format!(
                    "unsupported codec `{other}` in manifest.codecs"
                )));
            }
        }
    }
    Ok(())
}

fn validate_tensors(
    tensors: &BTreeMap<String, EncodedTensorSpec>,
    codecs: &BTreeMap<String, CodecDeclaration>,
    num_experts: Option<usize>,
    dir: &Path,
) -> Result<()> {
    if tensors.is_empty() {
        return Err(FormatError::Contract(
            "manifest.tensors must not be empty (at least one shard is required)".to_string(),
        ));
    }
    for (name, tensor) in tensors {
        if name.trim().is_empty() {
            return Err(FormatError::Contract(
                "tensor name must not be empty".to_string(),
            ));
        }
        reject_legacy_name(name, "tensor name")?;
        if !codecs.contains_key(&tensor.codec) {
            return Err(FormatError::Contract(format!(
                "tensor `{name}` references undeclared codec `{}`",
                tensor.codec
            )));
        }
        if tensor.shape.is_empty() || tensor.shape.contains(&0) {
            return Err(FormatError::Contract(format!(
                "tensor `{name}` shape {:?} must be non-empty with positive dimensions",
                tensor.shape
            )));
        }
        match tensor.codec.as_str() {
            CODEC_TRELLIS_W15 => validate_trellis_tensor(name, tensor, num_experts, dir)?,
            CODEC_AFFINE => validate_affine_tensor(name, tensor, dir)?,
            CODEC_RAW => validate_raw_tensor(name, tensor, dir)?,
            other => {
                return Err(FormatError::Contract(format!(
                    "tensor `{name}` uses unsupported codec `{other}`"
                )));
            }
        }
    }
    Ok(())
}

fn validate_trellis_tensor(
    name: &str,
    tensor: &EncodedTensorSpec,
    num_experts: Option<usize>,
    dir: &Path,
) -> Result<()> {
    if tensor.bits.is_some() || tensor.group_size.is_some() || tensor.dtype.is_some() {
        return Err(FormatError::Contract(format!(
            "trellis-w15 tensor `{name}` must not set bits, group_size, or dtype"
        )));
    }
    if let Some(groups) = &tensor.groups {
        if tensor.rate_n.is_some() || tensor.shard.is_some() {
            return Err(FormatError::Contract(format!(
                "ragged trellis-w15 tensor `{name}` must omit top-level rate_n and shard"
            )));
        }
        let ne = num_experts.ok_or_else(|| {
            FormatError::Contract(format!(
                "ragged trellis-w15 tensor `{name}` requires architecture.topology.num_experts"
            ))
        })?;
        validate_ragged_groups(name, &tensor.shape, groups, ne, dir)?;
        return Ok(());
    }

    let rate_n = tensor.rate_n.ok_or_else(|| {
        FormatError::Contract(format!("dense trellis-w15 tensor `{name}` requires rate_n"))
    })?;
    if trellis_w15_pair(rate_n).is_none() {
        return Err(FormatError::Contract(format!(
            "tensor `{name}` has invalid trellis-w15 rate_n {rate_n}"
        )));
    }
    if tensor.shape.len() != 2
        || !tensor.shape[0].is_multiple_of(128)
        || !tensor.shape[1].is_multiple_of(128)
    {
        return Err(FormatError::Contract(format!(
            "dense trellis-w15 tensor `{name}` shape {:?} must be 2D positive multiples of 128",
            tensor.shape
        )));
    }
    let shard = tensor.shard.as_deref().ok_or_else(|| {
        FormatError::Contract(format!("dense trellis-w15 tensor `{name}` requires shard"))
    })?;
    validate_non_empty_shard(dir, shard, &format!("tensor `{name}` shard"))?;
    Ok(())
}

fn validate_ragged_groups(
    name: &str,
    shape: &[usize],
    groups: &[RaggedGroupSpec],
    num_experts: usize,
    dir: &Path,
) -> Result<()> {
    if groups.is_empty() || groups.len() > MAX_RAGGED_GROUPS {
        return Err(FormatError::Contract(format!(
            "ragged tensor `{name}` group count {} must be in 1..={MAX_RAGGED_GROUPS}",
            groups.len()
        )));
    }
    if shape.len() != 3
        || shape[0] != num_experts
        || !shape[1].is_multiple_of(128)
        || !shape[2].is_multiple_of(128)
    {
        return Err(FormatError::Contract(format!(
            "ragged tensor `{name}` shape {shape:?} must be [{num_experts}, out%128==0, in%128==0]"
        )));
    }
    let mut total_count = 0usize;
    for (idx, group) in groups.iter().enumerate() {
        if group.group_id != idx {
            return Err(FormatError::Contract(format!(
                "ragged tensor `{name}` group index mismatch: expected group_id {idx}, got {}",
                group.group_id
            )));
        }
        if group.count == 0 {
            return Err(FormatError::Contract(format!(
                "ragged tensor `{name}` group {idx} count must be positive"
            )));
        }
        if trellis_w15_pair(group.rate_n).is_none() {
            return Err(FormatError::Contract(format!(
                "ragged tensor `{name}` group {idx} has invalid trellis-w15 rate_n {}",
                group.rate_n
            )));
        }
        validate_non_empty_shard(
            dir,
            &group.shard,
            &format!("ragged tensor `{name}` group {idx} shard"),
        )?;
        total_count = total_count.checked_add(group.count).ok_or_else(|| {
            FormatError::Contract(format!("ragged tensor `{name}` expert count overflow"))
        })?;
    }
    if total_count != num_experts {
        return Err(FormatError::Contract(format!(
            "ragged tensor `{name}` expert sum {total_count} != num_experts {num_experts}"
        )));
    }
    Ok(())
}

fn validate_ragged_gate_up_pairs(tensors: &BTreeMap<String, EncodedTensorSpec>) -> Result<()> {
    for (name, tensor) in tensors {
        let Some(groups) = &tensor.groups else {
            continue;
        };
        if let Some(prefix) = name.strip_suffix(".gate_proj") {
            let sibling = format!("{prefix}.up_proj");
            let up = tensors.get(&sibling).ok_or_else(|| {
                FormatError::Contract(format!(
                    "ragged tensor `{name}` is missing paired `{sibling}`"
                ))
            })?;
            let up_groups = up.groups.as_deref().ok_or_else(|| {
                FormatError::Contract(format!(
                    "paired `{sibling}` for ragged `{name}` must also declare ragged groups"
                ))
            })?;
            let same_split = groups.len() == up_groups.len()
                && groups.iter().zip(up_groups.iter()).all(|(g, u)| {
                    g.group_id == u.group_id && g.count == u.count && g.rate_n == u.rate_n
                });
            if !same_split {
                return Err(FormatError::Contract(format!(
                    "ragged `{name}` and `{sibling}` group splits do not match"
                )));
            }
        } else if let Some(prefix) = name.strip_suffix(".up_proj") {
            let sibling = format!("{prefix}.gate_proj");
            let gate = tensors.get(&sibling).ok_or_else(|| {
                FormatError::Contract(format!(
                    "ragged tensor `{name}` is missing paired `{sibling}`"
                ))
            })?;
            if gate.groups.is_none() {
                return Err(FormatError::Contract(format!(
                    "paired `{sibling}` for ragged `{name}` must also declare ragged groups"
                )));
            }
        }
    }
    Ok(())
}

fn validate_affine_tensor(name: &str, tensor: &EncodedTensorSpec, dir: &Path) -> Result<()> {
    if tensor.rate_n.is_some() || tensor.dtype.is_some() || tensor.groups.is_some() {
        return Err(FormatError::Contract(format!(
            "affine tensor `{name}` must not set rate_n, dtype, or groups"
        )));
    }
    let bits = tensor.bits.ok_or_else(|| {
        FormatError::Contract(format!("affine tensor `{name}` requires bits in {{4, 8}}"))
    })?;
    if !ALLOWED_AFFINE_BITS.contains(&bits) {
        return Err(FormatError::Contract(format!(
            "affine tensor `{name}` has unsupported bits {bits} (expected 4 or 8)"
        )));
    }
    let group_size = tensor.group_size.ok_or_else(|| {
        FormatError::Contract(format!(
            "affine tensor `{name}` requires group_size in {{32, 64, 128}}"
        ))
    })?;
    if !ALLOWED_AFFINE_GROUP_SIZES.contains(&group_size) {
        return Err(FormatError::Contract(format!(
            "affine tensor `{name}` has unsupported group_size {group_size} (expected 32, 64, or 128)"
        )));
    }
    let last_dim = *tensor.shape.last().unwrap_or(&0);
    if tensor.shape.len() < 2 || !last_dim.is_multiple_of(group_size) {
        return Err(FormatError::Contract(format!(
            "affine tensor `{name}` shape {:?} must be rank >= 2 with last dim divisible by {group_size}",
            tensor.shape
        )));
    }
    let shard = tensor
        .shard
        .as_deref()
        .ok_or_else(|| FormatError::Contract(format!("affine tensor `{name}` requires shard")))?;
    validate_non_empty_shard(dir, shard, &format!("tensor `{name}` shard"))?;
    Ok(())
}

fn validate_raw_tensor(name: &str, tensor: &EncodedTensorSpec, dir: &Path) -> Result<()> {
    if tensor.rate_n.is_some()
        || tensor.bits.is_some()
        || tensor.group_size.is_some()
        || tensor.groups.is_some()
    {
        return Err(FormatError::Contract(format!(
            "raw tensor `{name}` must not set rate_n, bits, group_size, or groups"
        )));
    }
    let dtype = tensor
        .dtype
        .as_deref()
        .ok_or_else(|| FormatError::Contract(format!("raw tensor `{name}` requires dtype")))?;
    if !ALLOWED_RAW_DTYPES.contains(&dtype) {
        return Err(FormatError::Contract(format!(
            "raw tensor `{name}` has unsupported dtype `{dtype}`"
        )));
    }
    let shard = tensor
        .shard
        .as_deref()
        .ok_or_else(|| FormatError::Contract(format!("raw tensor `{name}` requires shard")))?;
    validate_non_empty_shard(dir, shard, &format!("tensor `{name}` shard"))?;
    Ok(())
}

fn validate_aux_containers(
    aux_containers: &BTreeMap<String, AuxContainerSpec>,
    codecs: &BTreeMap<String, CodecDeclaration>,
    has_ple_layers: bool,
    dir: &Path,
) -> Result<()> {
    if has_ple_layers && !aux_containers.contains_key("ple") {
        return Err(FormatError::Contract(
            "topology declares ple_layer_ids but aux_containers.ple is missing".to_string(),
        ));
    }
    for (name, aux) in aux_containers {
        if name.trim().is_empty() {
            return Err(FormatError::Contract(
                "aux_containers key must not be empty".to_string(),
            ));
        }
        reject_legacy_name(name, "aux_containers key")?;
        reject_legacy_name(&aux.file, &format!("aux container `{name}` file"))?;
        if aux.container != CONTAINER_Q4PLES1 {
            return Err(FormatError::Contract(format!(
                "aux container `{name}` has unsupported container `{}`",
                aux.container
            )));
        }
        if aux.codec != CODEC_TRELLIS_W15 {
            return Err(FormatError::Contract(format!(
                "aux container `{name}` has unsupported codec `{}` (expected `{CODEC_TRELLIS_W15}`)",
                aux.codec
            )));
        }
        if !codecs.contains_key(&aux.codec) {
            return Err(FormatError::Contract(format!(
                "aux container `{name}` references undeclared codec `{}`",
                aux.codec
            )));
        }
        let builtin = verify_builtin_trellis_w15()?;
        if aux.codebook_digest != builtin {
            return Err(FormatError::Contract(format!(
                "aux container `{name}` codebook_digest mismatch: got {}, expected {builtin}",
                aux.codebook_digest
            )));
        }
        let path =
            validate_safe_relative_file(dir, &aux.file, &format!("aux container `{name}` file"))?;
        validate_q4ples1_file(&path, aux)?;
    }
    Ok(())
}
