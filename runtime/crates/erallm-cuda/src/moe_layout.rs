//! Fail-closed CUDA MoE storage-layout gate, run on the **Manifest** and Safetensors headers
//! before any weight is uploaded.
//!
//! The CUDA loaders (`cuda_engine_load_part2.cuh`, `cuda_engine_mtp.cu`) consume routed experts
//! as aligned ragged groups: `gate_proj` / `up_proj` / `down_proj` must share the group count and
//! per-group expert counts. Trunk layers require `.gN`-suffixed groups; only the MTP head also
//! accepts the bare single-group `<name>.{trellis,suh,svh}` layout.

use erallm_format::Manifest;
use erallm_runtime::{Result, RuntimeError};

const GATE_SUFFIX: &str = "mlp.switch_mlp.gate_proj";

/// Validate every routed-expert block against the layouts the CUDA kernels implement;
/// `has_key` reports whether a Safetensors key is present.
pub(crate) fn validate_cuda_moe_layout(
    manifest: &Manifest,
    has_key: impl Fn(&str) -> bool,
) -> Result<()> {
    for (name, gate) in &manifest.tensors {
        let Some(prefix) = name.strip_suffix(GATE_SUFFIX) else {
            continue;
        };
        let sibling = |proj: &str| {
            let key = format!("{prefix}mlp.switch_mlp.{proj}");
            manifest.tensors.get(&key).map(|t| (key, t))
        };
        let (Some((up_name, up)), Some((down_name, down))) =
            (sibling("up_proj"), sibling("down_proj"))
        else {
            return Err(RuntimeError::Format(format!(
                "CUDA MoE: `{name}` needs sibling up_proj and down_proj declarations"
            )));
        };
        let groups = |n: &str, t: &erallm_format::EncodedTensorSpec| {
            t.groups.clone().ok_or_else(|| {
                RuntimeError::Format(format!("CUDA MoE: `{n}` must be a ragged grouped tensor"))
            })
        };
        let (g, u, d) = (
            groups(name, gate)?,
            groups(&up_name, up)?,
            groups(&down_name, down)?,
        );
        if g.len() != u.len() || g.len() != d.len() {
            return Err(RuntimeError::Format(format!(
                "CUDA MoE: `{prefix}mlp.switch_mlp` group counts differ (gate {}, up {}, down {}); \
                 the CUDA kernels need aligned gate/up/down groups",
                g.len(),
                u.len(),
                d.len()
            )));
        }
        for ((gg, ug), dg) in g.iter().zip(&u).zip(&d) {
            if gg.group_id != ug.group_id
                || gg.group_id != dg.group_id
                || gg.count != ug.count
                || gg.count != dg.count
            {
                return Err(RuntimeError::Format(format!(
                    "CUDA MoE: `{prefix}mlp.switch_mlp` group {} expert counts differ \
                     (gate {}, up {}, down {})",
                    gg.group_id, gg.count, ug.count, dg.count
                )));
            }
        }
        let is_mtp = prefix.contains(".mtp.");
        // gate/up/down must all use the bare layout or all use `.gN` suffixes; never a mix.
        let bare_of = |n: &str| has_key(&format!("{n}.trellis"));
        let (bare, up_bare, down_bare) = (bare_of(name), bare_of(&up_name), bare_of(&down_name));
        if bare != up_bare || bare != down_bare {
            return Err(RuntimeError::Format(format!(
                "CUDA MoE: `{prefix}mlp.switch_mlp` mixes bare and `.gN` layouts \
                 (gate bare={bare}, up bare={up_bare}, down bare={down_bare})"
            )));
        }
        if bare && !is_mtp {
            return Err(RuntimeError::Format(format!(
                "CUDA MoE: trunk `{name}` uses the bare single-group layout; the CUDA trunk loader \
                 requires `.g0`-suffixed groups"
            )));
        }
    }
    Ok(())
}
