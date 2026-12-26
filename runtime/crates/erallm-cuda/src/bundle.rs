//! Discrete-VRAM host loader ([`CheckpointBundle`]) composing the native v1
//! [`CheckpointConfig`] (manifest metadata) with zero-copy Safetensors shard maps, host
//! embedding table, `Q4PLES1` PLE engine, and RoPE tables for the CUDA **Backend**.

use std::collections::HashMap;
use std::ops::Deref;
use std::path::Path;

use erallm_assets::{
    validate_ple_row_intervals, EmbedHostTable, PleHostEngine, PleSequenceHasher, PleTokenHasher,
    Q4Ples1Header, SafetensorsStore, DEFAULT_PLE_HEAD_OFFSETS, DEFAULT_PLE_HEAD_SIZES,
    DEFAULT_PLE_MULTS,
};
use erallm_runtime::{
    CheckpointConfig, CheckpointMeta, ModelConfig, QuantHint, Result, RopeTable, RuntimeError,
};

fn read_i64_tensor_slice(
    store: &SafetensorsStore,
    key: &str,
    expected_len: usize,
) -> Result<Vec<i64>> {
    let desc = store
        .descriptor(key)
        .ok_or_else(|| RuntimeError::Format(format!("missing PLE metadata tensor '{key}'")))?;
    if desc.dtype_name != "I64" {
        return Err(RuntimeError::Format(format!(
            "tensor '{key}': expected I64 dtype, got {}",
            desc.dtype_name
        )));
    }
    let bytes = store.tensor_bytes(key)?;
    if bytes.len() != expected_len * 8 {
        return Err(RuntimeError::Format(format!(
            "tensor '{key}': byte len {} != expected {}",
            bytes.len(),
            expected_len * 8
        )));
    }
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect())
}

/// Opened native v1 **Checkpoint** with mapped shards (0-GPU, zero weight copy).
///
/// Dereferences to [`CheckpointConfig`] for every metadata accessor.
#[derive(Debug)]
pub struct CheckpointBundle {
    cfg: CheckpointConfig,
    store: SafetensorsStore,
    ple_header: Option<Q4Ples1Header>,
}

impl Deref for CheckpointBundle {
    type Target = CheckpointConfig;

    fn deref(&self) -> &CheckpointConfig {
        &self.cfg
    }
}

impl CheckpointBundle {
    /// Open and validate a complete native v1 **Checkpoint** directory.
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_with_meta_gate(dir, |_| Ok(()))
    }

    /// Open a **Checkpoint**, running `config_gate` on the parsed [`ModelConfig`] before any shard
    /// is mapped.
    pub fn open_with_config_gate<F>(dir: &Path, config_gate: F) -> Result<Self>
    where
        F: FnOnce(&ModelConfig) -> Result<()>,
    {
        Self::open_with_meta_gate(dir, |meta| config_gate(&meta.config))
    }

    /// Open a **Checkpoint**, running `meta_gate` on the parsed [`CheckpointMeta`] before any shard
    /// is mapped or any PLE table is opened.
    pub fn open_with_meta_gate<F>(dir: &Path, meta_gate: F) -> Result<Self>
    where
        F: FnOnce(&CheckpointMeta) -> Result<()>,
    {
        let cfg = CheckpointConfig::open_with_meta_gate(dir, meta_gate)?;
        // SAFETY: manifest-declared Checkpoint shards are immutable read-only artifacts for the
        // lifetime of this bundle (the `SafetensorsStore::open_manifest` contract).
        let store = unsafe { SafetensorsStore::open_manifest(dir, cfg.manifest())? };
        crate::moe_layout::validate_cuda_moe_layout(cfg.manifest(), |k| {
            store.descriptor(k).is_some()
        })?;
        let ple_header = match cfg.ple_path() {
            Some(p) => Some(Q4Ples1Header::read_header(p)?),
            None => None,
        };
        Ok(Self {
            cfg,
            store,
            ple_header,
        })
    }

    /// Native **Checkpoint** configuration.
    pub fn checkpoint(&self) -> &CheckpointConfig {
        &self.cfg
    }

    /// Default affine quantization hint.
    pub fn default_quant(&self) -> QuantHint {
        self.cfg.default_quant()
    }

    /// Per-tensor affine quantization hints.
    pub fn quant_overrides(&self) -> &HashMap<String, QuantHint> {
        self.cfg.quant_overrides()
    }

    /// Borrow the zero-copy multi-shard [`SafetensorsStore`].
    pub fn store(&self) -> &SafetensorsStore {
        &self.store
    }

    /// Validated `Q4PLES1\0` header, if the **Manifest** declares a PLE table.
    pub fn ple_header(&self) -> Option<&Q4Ples1Header> {
        self.ple_header.as_ref()
    }

    /// Open a host-RAM [`PleHostEngine`] when a `Q4PLES1\0` file is present in the bundle.
    pub fn open_ple_engine(&self) -> Result<Option<PleHostEngine>> {
        match self.cfg.ple_path() {
            // SAFETY: the manifest-pinned Q4PLES1 table is immutable while the engine lives.
            Some(p) => Ok(Some(unsafe { PleHostEngine::open(p)? })),
            None => Ok(None),
        }
    }

    /// Open a host-RAM [`PleHostEngine`] without prefaulting OS pages yet (call `warm_pages()`
    /// after GPU upload and shard release to bound Linux host RAM peak).
    pub fn open_ple_engine_lazy(&self) -> Result<Option<PleHostEngine>> {
        match self.cfg.ple_path() {
            // SAFETY: the manifest-pinned Q4PLES1 table is immutable while the engine lives.
            Some(p) => Ok(Some(unsafe { PleHostEngine::open_lazy(p)? })),
            None => Ok(None),
        }
    }

    /// Build the authoritative [`PleSequenceHasher`] and `ple_weight_scale` from safetensors PLE
    /// metadata tensors (falling back to standard Qwen4 primes). The `Q4PLES1` header is the scale
    /// authority; an optional Safetensors `weight_scale` scalar must match it bit-exactly.
    pub fn open_ple_hasher_and_scale(&self) -> Result<(PleSequenceHasher, f32)> {
        let mut mults = DEFAULT_PLE_MULTS;
        let mut vsizes = DEFAULT_PLE_HEAD_SIZES;
        let mut offs = DEFAULT_PLE_HEAD_OFFSETS;
        let mut weight_scale = self.ple_header.as_ref().map_or(1.0f32, |h| h.weight_scale);
        let has_ple = self.cfg.layer_has_ple().iter().any(|&b| b);
        if has_ple {
            crate::validate_cuda_ple_hash_geometry(self.cfg.config(), self.cfg.ngram_size())?;
        }

        for (l_idx, &layer_ple) in self.cfg.layer_has_ple().iter().enumerate() {
            if !layer_ple {
                continue;
            }
            let prefix = format!("language_model.model.layers.{l_idx}.ple.ple_embedding");
            let k_mult = format!("{prefix}.layer_multipliers");
            let k_vsz = format!("{prefix}.ngram_heads_vocab_sizes");
            let k_off = format!("{prefix}.ngram_heads_offsets");
            if self.store.descriptor(&k_mult).is_some()
                || self.store.descriptor(&k_vsz).is_some()
                || self.store.descriptor(&k_off).is_some()
            {
                let m = read_i64_tensor_slice(&self.store, &k_mult, 3)?;
                let v = read_i64_tensor_slice(&self.store, &k_vsz, 16)?;
                let o = read_i64_tensor_slice(&self.store, &k_off, 16)?;
                mults.copy_from_slice(&m);
                vsizes.copy_from_slice(&v);
                offs.copy_from_slice(&o);
            }
            break;
        }
        if has_ple {
            let total_rows = self
                .ple_header
                .as_ref()
                .ok_or_else(|| {
                    RuntimeError::Format(
                        "checkpoint enables PLE layers but declares no Q4PLES1 PLE table".into(),
                    )
                })?
                .total_rows;
            validate_ple_row_intervals(&vsizes, &offs, total_rows)?;
        }
        // One PLE scale authority across every enabled PLE layer (any `ple_layer_ids` order).
        let store = &self.store;
        weight_scale = erallm_runtime::checkpoint::reconcile_ple_weight_scales(
            self.cfg.layer_has_ple(),
            weight_scale,
            |k| {
                let d = store.descriptor(k)?;
                // An unreadable present scalar fails closed in the reconcile (not "absent").
                Some((d.dtype_name.as_str(), store.tensor_bytes(k).unwrap_or(&[])))
            },
        )?;

        let hasher = PleTokenHasher::new(
            mults,
            vsizes,
            offs,
            self.cfg.ple_eos_token_id()?,
            self.cfg.config().vocab,
        )?;
        Ok((PleSequenceHasher::new(hasher), weight_scale))
    }

    /// Load the checkpoint's token embedding table into host RAM (BF16 / affine-8b / affine-4b)
    /// and verify its `[vocab_size, hidden_size]` geometry matches `architecture.topology`.
    pub fn open_embed_table(&self) -> Result<EmbedHostTable> {
        for base in ["language_model.model.embed_tokens"] {
            if self.store.descriptor(&format!("{base}.weight")).is_some() {
                let hint = self.cfg.quant_hint(base);
                let tbl = EmbedHostTable::from_store(&self.store, base, Some(hint.group_size))?;
                if tbl.hidden_size() != self.cfg.config().hidden_size {
                    return Err(RuntimeError::Format(format!(
                        "CheckpointBundle: '{base}' hidden_size {} != config.hidden_size {}",
                        tbl.hidden_size(),
                        self.cfg.config().hidden_size
                    )));
                }
                if tbl.vocab_size() != self.cfg.config().vocab {
                    return Err(RuntimeError::Format(format!(
                        "CheckpointBundle: '{base}' vocab_size {} != config.vocab {}",
                        tbl.vocab_size(),
                        self.cfg.config().vocab
                    )));
                }
                return Ok(tbl);
            }
        }
        Err(RuntimeError::Format(
            "CheckpointBundle: no embed_tokens.weight found in safetensors shards".into(),
        ))
    }

    /// Build precomputed FP32 cos/sin RoPE tables (Default or YaRN) up to `max_seq`.
    pub fn build_rope_table(&self, max_seq: usize) -> Result<RopeTable> {
        RopeTable::build(&self.cfg.config().rope, max_seq)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn release_uploaded(self) {
        self.store.release_uploaded();
    }

    /// Hint that the mapped shards are no longer needed without giving up the mappings.
    pub fn advise_dontneed_all(&self) -> Result<()> {
        for shard_idx in 0..self.store.files().len() {
            self.store.advise_dontneed_shard(shard_idx)?;
        }
        Ok(())
    }
}
