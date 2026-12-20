//! Canonical on-disk **Checkpoint** contract, **Manifest** validator, and `trellis-w15` verifier.

#![forbid(unsafe_code)]
#![warn(clippy::exhaustive_structs, clippy::exhaustive_enums)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

mod digest;
mod path_safety;
mod q4ples1;
mod safetensors_check;
/// Generated `trellis-w15` codebook constants (do not edit by hand).
pub mod trellis_w15_table;
mod validate;

pub use digest::{crc32_ieee, hex_encode, sha256_bytes, sha256_file, Sha256};
pub use q4ples1::{
    parse_q4ples1_header, validate_q4ples1_file, AuxContainerSpec, Q4Ples1Header,
    CONTAINER_Q4PLES1, Q4PLES1_HEADER_BYTES, Q4PLES1_HEAD_DIM, Q4PLES1_MAGIC, Q4PLES1_N_HEADS,
    Q4PLES1_SCALE_BITS, Q4PLES1_VERSION,
};
pub use trellis_w15_table::{
    CODEBOOK_DIGEST_PREFIX, CODEBOOK_DIGEST_SHA256, CODEBOOK_DIGEST_U32, RATE_N_HI, RATE_N_LO,
    TRELLIS_W15_TABLE, WINDOW_BITS, WINDOW_MASK,
};
pub use validate::validate_manifest;

/// Canonical format string required in every v1 **Manifest**.
pub const CHECKPOINT_FORMAT_ID: &str = "erallm-checkpoint";
/// Current supported **Format Version**.
pub const CHECKPOINT_FORMAT_VERSION: u32 = 1;
/// Canonical `trellis-w15` **Codec** identifier.
pub const CODEC_TRELLIS_W15: &str = "trellis-w15";
/// Canonical `affine` **Codec** identifier (4-bit / 8-bit group-quantized weights).
pub const CODEC_AFFINE: &str = "affine";
/// Canonical `raw` **Codec** identifier (uncompressed BF16/F16/I64/U16/U32 tensors).
pub const CODEC_RAW: &str = "raw";
/// Maximum number of expert rate groups allowed in one ragged MoE tensor.
pub const MAX_RAGGED_GROUPS: usize = 32;

/// Errors returned when validating a **Checkpoint** or **Codebook**.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FormatError {
    /// I/O error reading a checkpoint file.
    #[error("format I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parse failure on a manifest or vector file.
    #[error("invalid manifest JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// Contract violation (unsupported format/version, missing fields, or digest mismatch).
    #[error("format contract violation: {0}")]
    Contract(String),
}

/// Convenience result alias for `erallm-format`.
pub type Result<T> = std::result::Result<T, FormatError>;

/// Declared **Architecture** metadata inside a **Manifest**.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub struct ArchitectureSpec {
    /// Stable architecture identifier (for example `"qwen4_moe"`).
    pub id: String,
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Hidden width in elements.
    pub hidden_size: usize,
    /// Architecture topology parameters (for example `num_experts`, `layer_types`,
    /// attention/linear/indexer/RoPE/PLE hyperparameters).
    pub topology: BTreeMap<String, serde_json::Value>,
}

pub(crate) struct UniqueJson;

impl<'de> Deserialize<'de> for UniqueJson {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct UniqueJsonVisitor;

        impl<'de> serde::de::Visitor<'de> for UniqueJsonVisitor {
            type Value = UniqueJson;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("valid JSON with unique object keys")
            }

            fn visit_bool<E>(self, _: bool) -> std::result::Result<Self::Value, E> {
                Ok(UniqueJson)
            }

            fn visit_i64<E>(self, _: i64) -> std::result::Result<Self::Value, E> {
                Ok(UniqueJson)
            }

            fn visit_u64<E>(self, _: u64) -> std::result::Result<Self::Value, E> {
                Ok(UniqueJson)
            }

            fn visit_f64<E>(self, _: f64) -> std::result::Result<Self::Value, E> {
                Ok(UniqueJson)
            }

            fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                if safetensors_check::contains_legacy_name(v) {
                    return Err(serde::de::Error::custom(format!(
                        "forbidden legacy identifier in `{v}`"
                    )));
                }
                Ok(UniqueJson)
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(UniqueJson)
            }

            fn visit_none<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(UniqueJson)
            }

            fn visit_some<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                UniqueJson::deserialize(deserializer)
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                while seq.next_element::<UniqueJson>()?.is_some() {}
                Ok(UniqueJson)
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut seen = BTreeSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if safetensors_check::contains_legacy_name(&key) {
                        return Err(serde::de::Error::custom(format!(
                            "forbidden legacy identifier in key `{key}`"
                        )));
                    }
                    if !seen.insert(key.clone()) {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate JSON key `{key}`"
                        )));
                    }
                    let _ = map.next_value::<UniqueJson>()?;
                }
                Ok(UniqueJson)
            }
        }

        deserializer.deserialize_any(UniqueJsonVisitor)
    }
}

/// Declared **Codec** entry inside a **Manifest**.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Default)]
#[non_exhaustive]
pub struct CodecDeclaration {
    /// Full 64-hex SHA-256 digest of the canonical codebook table (required for `trellis-w15`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub codebook_digest: Option<String>,
    /// 8-hex digest prefix matching container headers (required for `trellis-w15`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub digest_prefix: Option<String>,
}

impl<'de> Deserialize<'de> for CodecDeclaration {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct CodecDeclarationVisitor;

        impl<'de> serde::de::Visitor<'de> for CodecDeclarationVisitor {
            type Value = CodecDeclaration;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a codec declaration JSON object")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut seen = BTreeSet::new();
                let mut codebook_digest: Option<String> = None;
                let mut digest_prefix: Option<String> = None;
                while let Some(key) = map.next_key::<String>()? {
                    if safetensors_check::contains_legacy_name(&key) {
                        return Err(serde::de::Error::custom(format!(
                            "forbidden legacy identifier in codec key `{key}`"
                        )));
                    }
                    if !seen.insert(key.clone()) {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate JSON key `{key}`"
                        )));
                    }
                    match key.as_str() {
                        "codebook_digest" => {
                            codebook_digest = Some(map.next_value::<String>()?);
                        }
                        "digest_prefix" => {
                            digest_prefix = Some(map.next_value::<String>()?);
                        }
                        _ => {
                            let _ = map.next_value::<UniqueJson>()?;
                        }
                    }
                }
                Ok(CodecDeclaration {
                    codebook_digest,
                    digest_prefix,
                })
            }
        }

        deserializer.deserialize_map(CodecDeclarationVisitor)
    }
}

/// One expert rate group inside a ragged MoE `trellis-w15` **Encoded Tensor**.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub struct RaggedGroupSpec {
    /// Zero-based contiguous group identifier (`0..G`, `G <= 32`).
    pub group_id: usize,
    /// Positive number of experts assigned to this group.
    pub count: usize,
    /// Even `trellis-w15` rate `n` in `16..=128`.
    pub rate_n: usize,
    /// Relative shard file name inside the **Checkpoint** directory.
    pub shard: String,
}

/// Descriptor for a single **Encoded Tensor** declared in a **Manifest**.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub struct EncodedTensorSpec {
    /// Canonical **Codec** identifier (`"trellis-w15"`, `"affine"`, or `"raw"`).
    pub codec: String,
    /// Even trellis rate `n` in `16..=128` (required for dense `trellis-w15`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_n: Option<usize>,
    /// Logical tensor dimensions (1D norms, 2D matrices, 3D conv/MoE weights).
    pub shape: Vec<usize>,
    /// Relative shard file name inside the **Checkpoint** directory (required unless `groups` is set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard: Option<String>,
    /// Raw tensor dtype (`"BF16"`, `"F16"`, `"I64"`, `"U16"`, or `"U32"`; required for `"raw"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
    /// Affine quantization bitwidth (`4` or `8`; required for `"affine"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bits: Option<u8>,
    /// Affine quantization group size (`32`, `64`, or `128`; required for `"affine"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_size: Option<usize>,
    /// Expert rate groups for ragged MoE `trellis-w15` tensors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub groups: Option<Vec<RaggedGroupSpec>>,
}

/// Root **Manifest** (`manifest.json`) of an immutable **Checkpoint**.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub struct Manifest {
    /// Format identifier; must equal [`CHECKPOINT_FORMAT_ID`].
    pub format: String,
    /// Format version; must equal [`CHECKPOINT_FORMAT_VERSION`].
    pub format_version: u32,
    /// **Architecture** descriptor.
    pub architecture: ArchitectureSpec,
    /// Registered **Codecs** referenced by tensors and auxiliary containers.
    pub codecs: BTreeMap<String, CodecDeclaration>,
    /// **Encoded Tensors** included in the checkpoint.
    pub tensors: BTreeMap<String, EncodedTensorSpec>,
    /// Authoritative EOS token IDs.
    pub eos_token_ids: Vec<u32>,
    /// Auxiliary binary containers (such as `Q4PLES1` PLE tables; `{}` when unused).
    pub aux_containers: BTreeMap<String, AuxContainerSpec>,
}

/// Compute the full 64-hex SHA-256 digest of a `trellis-w15` `(mult, mask)` table.
pub fn compute_trellis_w15_digest(rows: &[(u32, u32)], n_lo: usize) -> String {
    let mut buf = String::with_capacity(rows.len() * 24);
    for (i, &(mult, mask)) in rows.iter().enumerate() {
        let n = n_lo + 2 * i;
        let _ = writeln!(&mut buf, "{n},{mult:08x},{mask:08x}");
    }
    hex_encode(&sha256_bytes(buf.as_bytes()))
}

/// Verify the compiled `TRELLIS_W15_TABLE` matches its pinned SHA-256 digest.
pub fn verify_builtin_trellis_w15() -> Result<String> {
    let got = compute_trellis_w15_digest(&TRELLIS_W15_TABLE, RATE_N_LO);
    if got != CODEBOOK_DIGEST_SHA256 {
        return Err(FormatError::Contract(format!(
            "trellis-w15 digest mismatch: got {got}, expected {CODEBOOK_DIGEST_SHA256}"
        )));
    }
    if !got.starts_with(CODEBOOK_DIGEST_PREFIX) {
        return Err(FormatError::Contract(format!(
            "trellis-w15 prefix mismatch: {got} does not start with {CODEBOOK_DIGEST_PREFIX}"
        )));
    }
    Ok(got)
}

/// Lookup `(mult, mask)` for an even rate `rate_n` in `16..=128`.
pub fn trellis_w15_pair(rate_n: usize) -> Option<(u32, u32)> {
    if !(RATE_N_LO..=RATE_N_HI).contains(&rate_n) || !rate_n.is_multiple_of(2) {
        return None;
    }
    TRELLIS_W15_TABLE.get((rate_n - RATE_N_LO) / 2).copied()
}

/// Parse a `manifest.json` payload fail-closed, rejecting duplicate JSON keys at any depth.
pub fn parse_manifest_json(raw: &str) -> Result<Manifest> {
    let _ = serde_json::from_str::<UniqueJson>(raw)?;
    Ok(serde_json::from_str::<Manifest>(raw)?)
}

/// Open and validate a **Checkpoint** directory fail-closed. `manifest.json` must be a regular
/// file; a symlink (including a dangling one) is rejected before it is read.
pub fn open_checkpoint(dir: &Path) -> Result<Manifest> {
    safetensors_check::validate_checkpoint_dir_layout(dir)?;
    let manifest_path = dir.join("manifest.json");
    if !fs::symlink_metadata(&manifest_path)?.file_type().is_file() {
        return Err(FormatError::Contract(format!(
            "{}: manifest.json must be a regular file (symlinks are rejected)",
            manifest_path.display()
        )));
    }
    let raw = fs::read_to_string(&manifest_path)?;
    let manifest = parse_manifest_json(&raw)?;
    validate_manifest(&manifest, dir)?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_trellis_w15_digest_matches_pinned_sha256() {
        let digest = verify_builtin_trellis_w15().expect("builtin table must verify");
        assert_eq!(digest, CODEBOOK_DIGEST_SHA256);
        assert!(digest.starts_with("37f72431"));
        assert_eq!(trellis_w15_pair(16), Some((0x84d1_cf89, 0x8fe0_8947)));
        assert_eq!(trellis_w15_pair(17), None);
        assert_eq!(trellis_w15_pair(128), Some((0x8000_3811, 0x8ffc_8ffc)));
    }

    #[test]
    fn streaming_sha256_and_crc32_match_known_vectors() {
        assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
        let msg = b"the quick brown fox jumps over the lazy dog repeated twice for multi-block sha256 verification!";
        let mut h = Sha256::new();
        h.update(&msg[..17]);
        h.update(&msg[17..65]);
        h.update(&msg[65..]);
        assert_eq!(h.finalize(), sha256_bytes(msg));
    }
}
