# erallm-quant

Low-bit quantization recipes and native `erallm-checkpoint` v1 exporters for [EraLLM](https://erallm.dev), built on the `trellis-w15` 57-rate sliding-window trellis codec and cross-layer dynamic-programming rate allocation.

## Notes on v0.1

- Core schema validation, preset and unified-policy inspection (`erallm-quant presets [--unified] [--json]`), allocation planning, and dry-run inspection require only `erallm-format` and `numpy`.
- Install from PyPI with `uv pip install erallm-quant` (optional PyTorch extra: `uv pip install "erallm-quant[torch]"`; Linux CUDA extra with Triton and NVML: `uv pip install "erallm-quant[cuda]"`). From a repository checkout, run `uv sync --frozen --dev` (or `uv sync --frozen --dev --package erallm-quant --extra torch`).
- Among published Hugging Face v2 checkpoints locked in `eval/published/checkpoints.json` (`norm_convention = "zero_centred"`, `erallm-checkpoint` `format_version = 1`), `3.3bpw` (`efee59b2`) was exported end-to-end via the unified `schema_version = 2` policy, while `4.2bpw` (`fc16d853`), `5.1bpw` (`a7cb3b23`), and `6.1bpw` (`78351087`) match the v2 zero-centred checkpoint format (`format_version = 1`) from pre-unification v1 export scripts (with `5.1bpw` using uniform `u=3584` repack). Legacy `schema_version = 1` presets (`4.2bpw`, `3.3bpw` in `public_presets.json`) remain supported for backward compatibility; running either legacy presets or unified policy operating points requires a site profile (`--site <site.json>` or `ERALLM_QUANT_SITE`) and site variables (`--set KEY=VALUE`). Standalone BF16-to-checkpoint quantization without precomputed intermediates is on the roadmap.

## Unified Quantization Policy (`schema_version = 2`)

`erallm_quant.policy` (`UNIFIED_POLICY_TABLE`, `resolve_recipe`, `resolve_unified_config`, `ModelGeometry`, `PredictedBytes`, `ResolvedRecipe`) maps a target public BPW within `+/-0.05` bpw (`POLICY_MATCH_TOLERANCE_BPW`, fail-closed otherwise) to one deterministic `schema_version = 2` recipe across 4 operating points for `Qwen4-35B-A3B`. Both `schema_version = 1` and `schema_version = 2` recipes emit native `erallm-checkpoint` `format_version = 1` directories (`manifest.json` + Safetensors shards + `ple_table.bin`); `schema_version = 1` recipes preserve their pinned fingerprints and reject v2-only keys.

| Operating point | `ple_bits` (`code_bits`) | `trunk_codec` / `lm_head_codec` | `aux_codec` | `bf16_prefix_layers` | `u_ref` / `units_run` | `max_total_gib` | `recommended_probit_sigma` (`tau = 1.5`) |
|---|---:|---|---|---:|---|---:|---:|
| `3.3bpw` | `3` (`384`) | `trellis-w15` / `trellis-w15` | `affine` (`g64`) | `0` | `2384` / `2384` | `22.0` | `None` |
| `4.2bpw` | `4` (`512`) | `trellis-w15` / `trellis-w15` | `affine` (`g64`) | `0` | `3136` / `3072` | `28.0` | `0.045` |
| `5.1bpw` | `5` (`640`) | `affine` (`g64`) / `affine` (`g64`) | `raw` | `6` | `3584` / `3584` | `34.0` | `0.035` |
| `6.1bpw` | `6` (`768`) | `affine` (`g64`) / `affine` (`g64`) | `raw` | `6` | `4480` / `4480` | `41.0` | `0.025` |

All 4 unified operating points use `norm_convention = "zero_centred"` (storing raw HF RMSNorm weights and writing `architecture.topology.norm_convention = "zero_centred"` into `manifest.json`) and `DenseExportPolicy` (`erallm_quant.dense.policy`). `units_run` is the pass-1 per-layer candidate-envelope midpoint, while `u_ref` is the pass-2 cross-layer Fisher average budget per layer. Runtime probit routing defaults to OFF (`probit_default_enabled = false`); `3.3bpw` leaves `recommended_probit_sigma = None`.

## Unified Automatic Joint-Allocation Planner (`schema_version = 3`)

`erallm_quant.planner` (`CurveBank`, `Site`, `SiteOption`, `BudgetSpec`, `AllocationPlan`, `plan`, `fit_group_kappas`, `select_rho`, `BudgetInfeasibleError`) solves automatic cross-site allocation across `ple`, `lm_head`, `embed`, `trunk_l`, `aux_l`, and `experts_l` from a SHA-256 content-addressed `CurveBank` JSON under conservative disk (`B`) plus optional GPU-resident (`A`) and per-token read (`R`) caps. `schema_version = 3` recipes embed the resulting `planner` section (`plan_sha256`, `bank_sha256`, `units_by_layer`, per-layer `trunk_codecs` / `aux_codecs`, `lm_head_codec`, `ple_bits`, `kappa`, `rho`, `budget_caps`) and resolve directly into `DenseExportPolicy` and `units_by_layer` without altering frozen `schema_version = 1` or `schema_version = 2` fingerprints.

Scope boundary: `erallm_quant.planner` provides planner-level model generality (omitting PLE or MoE sites when absent, collapsing tied embeddings to one site, restricting non-128-divisible shapes to `affine` / `raw`, and forcing `rho = 0.0` when Fisher weights are absent), while the native inference runtime still targets `qwen4_moe` / `qwen4_exp`.

## CLI Workflow and Preflight Guards

- `erallm-quant plan-bank --bank <bank.json> --bpw <float> [--resident-cap-gib <float>] [--read-cap-gib <float>] [--rho 0.0|0.5|1.0] [--json]`: solve unified joint allocation from a `CurveBank` JSON (CPU-only; also accepts `--disk-cap-gib`, `--kappa-json`, `--cell-bytes`, `--out`).

- `erallm-quant presets [--json]`: list published v1 presets (`4.2bpw`, `3.3bpw`).
- `erallm-quant presets --unified [--json]`: list all 4 unified `schema_version = 2` operating points (`3.3`, `4.2`, `5.1`, `6.1` bpw) with predicted BPW (and policy fingerprints in `--json` output; CPU-only).
- `erallm-quant validate --bpw <X.Y>` and `erallm-quant plan --bpw <X.Y>` (with optional `--expert-calib-bundle <path>`, `--dense-calib-bundle <path>`) or `--config <recipe.json>` (bundle flags are rejected with `--config`); both require site configuration (`--site <site.json>` or `ERALLM_QUANT_SITE` plus required `--set KEY=VALUE` variables): validate budgets and policy invariants, and emit canonical execution plans (reporting `cross_layer_u_ref`, `cross_layer_units_total`, and atomic stages `["experts", "export"]` or `["allocate", "export"]`).
- `erallm-quant run --bpw <X.Y> --unified --stage all [--dry-run]` (with optional `--expert-calib-bundle`, `--dense-calib-bundle`, `--site`, `--set`): executes unified atomic `schema_version = 2` stages under one `flock` lock and routes `--bpw` dry-run and execution payloads through public BPW path/token redaction.
- Preflight guards fail before GPU work (including in `--dry-run`):
  - Enforces site `allowed_read_roots`, `allowed_write_roots`, `allowed_cache_roots`, and `allowed_lock_paths`, including an upfront `check_read_path` on the staged `experts` directory under unified atomic `--stage all` (so sites missing `candidate_root` from `allowed_read_roots` fail immediately) and on any reused PLE binary path.
  - Rejects bidirectional nesting between `--job-dir` and `--out-dir` (neither directory may equal or contain the other).
  - Rejects `--packed-experts-dir` under unified atomic `--stage all` (use `--stage dense` or `--stage export --experts-dir` instead).
- During dense export (before calibration or GPU execution), reused PLE binaries are also checked to confirm their header bit-width matches the configured `ple_bits`.

## Decontaminated Calibration Bundle Contract

`erallm_quant.calib_bundle` (`CALIB_BUNDLE_SCHEMA_VERSION = 1`, `CalibBundleMetadata`, `validate_calib_bundle`) validates optional on-policy or mixed-domain calibration bundles wired through `calib.expert_calib_bundle` / `--expert-calib-bundle` and `calib.dense_calib_bundle` / `--dense-calib-bundle`:

- Strict JSON manifest keys: `schema_version` (`1`), `bundle_id`, relative symlink-free `tokens_file` (`.npz`, `.npy`, or `.u32`, contained inside the bundle directory), 64-hex `tokens_sha256`, `n_seqs`, `window_len` (`512`), `domain_mixture` (positive counts summing to `n_seqs`), `tokenizer_revision`, `generation` (`{seed, temperature, top_p}`), `source_license`, `source_provenance`, and optional `fisher_sha256`.
- Exact SHA-256 verification of `tokens_file`, strict integer dtype (`kind in ("i", "u")`), and `[0, VOCAB)` token bounds before `int64` conversion.
- Mandatory non-vacuous 16-gram zero-overlap decontamination against `eval_exclusion_paths` (including `calib.public_kld_npz` when wired into dense or expert quantization).

## Links

- Documentation and measured results: <https://erallm.dev>
- Source repository: <https://github.com/erallm/erallm>
- Published checkpoints: <https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589>
- Release policy: <https://github.com/erallm/erallm/blob/main/RELEASES.md>

## License

Apache License 2.0.
