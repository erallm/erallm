//! Open pluggable backend registration seam ([`BackendFactory`], [`BackendLoadSpec`], [`BackendCatalog`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::backend::StepDevice;
use crate::driver::GenerationDriver;
use crate::error::{Result, RuntimeError};
use crate::speculative_mode::SpeculativeMode;

/// Default prefill batch chunk ceiling (`256`).
pub const DEFAULT_PREFILL_M: usize = 256;

/// Platform-agnostic configuration passed across [`BackendFactory::open`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BackendLoadSpec {
    /// Native erallm-checkpoint v1 directory (`manifest.json`, Safetensors shards, optional `ple_table.bin`).
    pub checkpoint_dir: PathBuf,
    /// Optional logical model identifier override (defaults to directory basename or backend fallback).
    pub served_name: Option<String>,
    /// Maximum KV context length allocated on discrete-VRAM backends (default `8192`).
    pub max_seq: i32,
    /// Whether `max_seq` was explicitly requested by the caller (default `false`).
    pub max_seq_explicit: bool,
    /// Accelerator device ordinal (default `0`).
    pub device_id: i32,
    /// Requested **Speculative Decoding** mode (default [`SpeculativeMode::Auto`]).
    pub speculative: SpeculativeMode,
    /// Draft tokens per verify round (`None` = adaptive; `Some(n)` fixes verify width `n + 1`).
    pub num_speculative_tokens: Option<usize>,
    /// Maximum prefill batch chunk width (`1..=256`, default `256`).
    pub prefill_m: usize,
    /// Whether `prefill_m` was explicitly requested by the caller (default `false`).
    pub prefill_m_explicit: bool,
    /// Whether prompt prefix KV caching is enabled across requests (default `true`; `erallm bench`
    /// disables it by default for uncached prefill benchmarking unless `--prefix-cache` is passed).
    pub prefix_cache: bool,
    /// Open backend-specific extension options without changing L0/L3 interfaces.
    pub extra: BTreeMap<String, String>,
}

impl BackendLoadSpec {
    /// Construct a default load specification for `checkpoint_dir`.
    pub fn new(checkpoint_dir: impl Into<PathBuf>) -> Self {
        Self {
            checkpoint_dir: checkpoint_dir.into(),
            served_name: None,
            max_seq: 8192,
            max_seq_explicit: false,
            device_id: 0,
            speculative: SpeculativeMode::Auto,
            num_speculative_tokens: None,
            prefill_m: DEFAULT_PREFILL_M,
            prefill_m_explicit: false,
            prefix_cache: true,
            extra: BTreeMap::new(),
        }
    }

    /// Resolve effective logical model identifier.
    pub fn effective_model_name(&self, fallback: &str) -> String {
        if let Some(name) = &self.served_name {
            return name.clone();
        }
        self.checkpoint_dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty() && *s != ".")
            .unwrap_or(fallback)
            .to_string()
    }

    /// Reject any key in [`Self::extra`] not listed in `allowed`.
    pub fn reject_unknown_extra(&self, backend: &str, allowed: &[&str]) -> Result<()> {
        for key in self.extra.keys() {
            if !allowed.contains(&key.as_str()) {
                return Err(RuntimeError::InvalidInput(format!(
                    "backend '{backend}' does not support --backend-opt key '{key}'"
                )));
            }
        }
        Ok(())
    }
}

/// Summary entry returned by [`BackendCatalog::list`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BackendDescriptor {
    /// Stable lowercase backend identifier (`"metal"`, `"cuda"`, `"mock"`, ...).
    pub id: &'static str,
    /// `"auto"` selection priority (higher wins).
    pub priority: u8,
    /// Whether this backend is compiled and available on the host.
    pub available: bool,
}

/// Platform-agnostic 0-GPU diagnostic key/value telemetry reported by [`BackendFactory::diagnose`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct BackendDiagnostics {
    /// Ordered key/value diagnostic attributes (e.g. `prefill_m_max`, `hc2mma_m1`, `cuda_feature`).
    pub details: BTreeMap<String, String>,
}

/// Pluggable factory seam implemented by every L2 backend crate (`erallm-metal`, `erallm-cuda`,
/// `erallm-runtime::mock`, and future Vulkan / ROCm / CPU adapters).
pub trait BackendFactory: Send + Sync {
    /// Stable lowercase backend identifier (e.g. `"metal"`, `"cuda"`, `"mock"`).
    fn id(&self) -> &'static str;

    /// `"auto"` selection priority (higher wins; hardware adapters typically use `100`, mock `10`).
    fn priority(&self) -> u8;

    /// Whether this backend is compiled and available on the current host.
    fn is_available(&self) -> bool;

    /// Whether `"auto"` resolution may select this backend (hardware backends return `true`;
    /// synthetic or test-only backends such as `mock` return `false`).
    fn auto_selectable(&self) -> bool {
        true
    }

    /// Open a concrete [`StepDevice`] adapter for `spec`.
    fn open(&self, spec: &BackendLoadSpec) -> Result<Box<dyn StepDevice>>;

    /// Report 0-GPU build/runtime diagnostics for `erallm check`.
    fn diagnose(&self) -> BackendDiagnostics {
        BackendDiagnostics::default()
    }

    /// Optional 0-GPU offline artifact audit export into `out_dir` (e.g. Metal shader dumps).
    fn audit_artifacts(&self, _arch: &str, _out_dir: &Path) -> Result<Vec<PathBuf>> {
        Err(RuntimeError::BackendUnavailable {
            backend: self.id().to_string(),
            reason: format!(
                "backend '{}' does not provide offline audit artifacts",
                self.id()
            ),
        })
    }

    /// Optional 0-GPU offline export of one named audit artifact (e.g. `"stq"`).
    fn audit_named_artifact(&self, name: &str, _arch: &str) -> Result<String> {
        Err(RuntimeError::BackendUnavailable {
            backend: self.id().to_string(),
            reason: format!(
                "backend '{}' does not provide offline audit artifact '{name}'",
                self.id()
            ),
        })
    }
}

/// Open table-driven catalog resolving `"auto"` or explicit backend IDs into [`GenerationDriver`].
#[derive(Default)]
pub struct BackendCatalog {
    factories: Vec<Box<dyn BackendFactory>>,
}

impl BackendCatalog {
    /// Construct an empty backend catalog.
    pub fn new() -> Self {
        Self {
            factories: Vec::new(),
        }
    }

    /// Register a [`BackendFactory`], replacing any existing entry with the same `id`.
    pub fn register(&mut self, factory: Box<dyn BackendFactory>) -> &mut Self {
        let id = factory.id();
        if let Some(slot) = self.factories.iter_mut().find(|f| f.id() == id) {
            *slot = factory;
        } else {
            self.factories.push(factory);
        }
        self
    }

    /// List registered backends sorted by descending priority, then ascending ID.
    pub fn list(&self) -> Vec<BackendDescriptor> {
        let mut items: Vec<BackendDescriptor> = self
            .factories
            .iter()
            .map(|f| BackendDescriptor {
                id: f.id(),
                priority: f.priority(),
                available: f.is_available(),
            })
            .collect();
        items.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.id.cmp(b.id)));
        items
    }

    /// Collect 0-GPU diagnostics for every registered backend sorted like [`Self::list`].
    pub fn diagnose_all(&self) -> Vec<(BackendDescriptor, BackendDiagnostics)> {
        let mut items: Vec<(BackendDescriptor, BackendDiagnostics)> = self
            .factories
            .iter()
            .map(|f| {
                (
                    BackendDescriptor {
                        id: f.id(),
                        priority: f.priority(),
                        available: f.is_available(),
                    },
                    f.diagnose(),
                )
            })
            .collect();
        items.sort_by(|a, b| {
            b.0.priority
                .cmp(&a.0.priority)
                .then_with(|| a.0.id.cmp(b.0.id))
        });
        items
    }

    /// Look up any registered factory by ID (even if unavailable on this host).
    pub fn find(&self, id: &str) -> Option<&dyn BackendFactory> {
        let norm = id.trim();
        self.factories
            .iter()
            .find(|f| f.id().eq_ignore_ascii_case(norm))
            .map(|f| f.as_ref())
    }

    /// Resolve `"auto"` (highest-priority available auto-selectable backend) or an explicit backend ID.
    pub fn resolve(&self, requested: &str) -> Result<&dyn BackendFactory> {
        let norm = requested.trim().to_ascii_lowercase();
        if norm.is_empty() || norm == "auto" {
            let mut best: Option<&dyn BackendFactory> = None;
            for f in &self.factories {
                if !f.is_available() || !f.auto_selectable() {
                    continue;
                }
                match best {
                    None => best = Some(f.as_ref()),
                    Some(cur)
                        if (f.priority(), cur.id()) > (cur.priority(), f.id())
                            || (f.priority() > cur.priority()) =>
                    {
                        best = Some(f.as_ref());
                    }
                    _ => {}
                }
            }
            return best.ok_or_else(|| RuntimeError::BackendUnavailable {
                backend: "auto".into(),
                reason: "no hardware backend is available on this host or build configuration \
                         (the synthetic 'mock' backend is opt-in via `--backend mock`; \
                         on Linux NVIDIA GPUs, install with `cargo install --locked erallm --features cuda`)"
                    .into(),
            });
        }

        let Some(found) = self
            .factories
            .iter()
            .find(|f| f.id().eq_ignore_ascii_case(&norm))
        else {
            let registered: Vec<&str> = self.list().into_iter().map(|d| d.id).collect();
            return Err(RuntimeError::InvalidInput(format!(
                "unknown backend '{norm}' (expected auto or one of: {})",
                registered.join(", ")
            )));
        };

        if !found.is_available() {
            return Err(RuntimeError::BackendUnavailable {
                backend: found.id().to_string(),
                reason: format!(
                    "backend '{}' is not available on this host or build configuration",
                    found.id()
                ),
            });
        }
        Ok(found.as_ref())
    }

    /// Resolve `requested`, open its [`StepDevice`] adapter, and wrap it in a [`GenerationDriver`].
    pub fn open(&self, requested: &str, spec: &BackendLoadSpec) -> Result<GenerationDriver> {
        let factory = self.resolve(requested)?;
        let device = factory.open(spec)?;
        Ok(GenerationDriver::new(device))
    }
}
