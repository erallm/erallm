// Single source of truth for every number on erallm.dev.
// Values are copied from eval/published/metrics.json (schema v2, 2026-12-30). Keep README.md,
// public/llms.txt and docs/hf_model_cards/ in sync when anything here changes, then run
// `python3 scripts/metrics_checks.py check .`.

export type Family = "era" | "ud" | "exl3" | "ista" | "ggml";
/** Families in display order: EraLLM first, then external baselines. */
export const FAMILIES: readonly Family[] = ["era", "ud", "exl3", "ista", "ggml"];
export type Kind = "export" | "baseline";
/** Which KL view a chart shows: Public 530k token-mean or Chat 152-item macro average. */
export type Metric = "kl" | "chatKl";

export interface Point {
  id: string;
  name: string;
  short: string;
  family: Family;
  kind: Kind;
  /** Disk footprint of all runnable weights, GiB (rounded to 2 decimals for display). */
  disk: number;
  /** Exact raw disk footprint in bytes when verified to the byte, used to compute GiB deltas before rounding. */
  diskBytes?: number;
  /** Weights without the PLE table (non-PLE shards), GiB. null when not in the evidence. */
  gpu: number | null;
  /** Public 530k: token-mean full-vocab FP64 KL vs base_fp32. */
  kl: number;
  /** Chat 152i: equal-weighted macro KL across four task strata (think_long, think_short, cot_nothink, ifeval). */
  chatKl: number;
  note?: string;
}

/** Date of the published metrics (eval/published/metrics.json `metrics_date`). */
export const METRICS_DATE = "2026-12-30";
/** Last content change of the page (JSON-LD dateModified, sitemap lastmod). */
export const PAGE_DATE = "2026-12-30";
export const TOKENS = { total: "530k", sequences: 1038, length: 512 };
/** Scoring protocol shared by every point: full-vocabulary FP64 KL against the FP32-evaluated BF16 teacher. */
export const PROTOCOL = {
  label: "Full-vocab FP64 KL vs base_fp32 · TF32=off",
  reference: "base_fp32",
  routing: "hard top-8",
  publicTokens: "530,418",
  chatItems: 152,
  chatTokens: "330,812",
  /** Equal-weighted Chat 152i task strata (eval/published/metrics.json `chat_metric`). */
  chatStrata: "4 task strata",
  chatStrataList: "think_long, think_short, cot_nothink, ifeval",
  /** Cross-GPU parity anchors: max |ΔKL| of a re-scored baseline on another GPU vs the RTX 4090 run. */
  parity: "T4 (UD-Q4_K_XL) and L4 (ExLlamaV3 4.17bpw) within 3.96e-5 of RTX 4090",
} as const;
export const PARAMS = 56_376_690_595;
/** Manifest SHA-256 prefixes of the exported checkpoints (eval/published/checkpoints.json). */
export const MANIFESTS = { "3.3bpw": "efee59b2", "4.2bpw": "fc16d853", "5.1bpw": "a7cb3b23", "6.1bpw": "78351087" } as const;
/** Exported rates, smallest first. */
export const RATES = ["3.3bpw", "4.2bpw", "5.1bpw", "6.1bpw"] as const;
export const BASE = "Qwen4-35B-A3B";
export const HF_ORG = "erallm-dev";
/** Published checkpoint name, one HuggingFace repository per published rate: <base>-EraLLM-<rate>. */
export const ckptName = (rate: string, base: string = BASE) => `${base}-EraLLM-${rate}`;
export const hfRepo = (rate: string, base: string = BASE) => `${HF_ORG}/${ckptName(rate, base)}`;
export const hfRepoUrl = (rate: string) => `https://huggingface.co/${HF_ORG}/${ckptName(rate)}`;
export const HF_COLLECTION = "https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589";
export const REPO = "https://github.com/erallm/erallm";
/** Current published release tag across GitHub Releases, crates.io and PyPI. */
export const VERSION = "v0.3.0";
/** Prebuilt binary platforms shipped by VERSION on GitHub Releases (managed by scripts/release.py prepare). */
export const RELEASE_PLATFORMS = "macOS Metal, Linux nocuda, and Windows x64 CUDA/nocuda";
/** Runtime release and commit that produced the published RTX 4090 benchmark table in eval/published/metrics.json. */
export const RTX4090_MEASURED = { version: "v0.3.0", git: "93ac691" } as const;
export const RELEASE_URL = `${REPO}/releases/tag/${VERSION}`;
export const CRATES_URL = "https://crates.io/crates/erallm";
export const PYPI_URL = "https://pypi.org/project/erallm/";
export const SITE = "https://erallm.dev";

export const points: Point[] = [
  { id: "e33", name: "EraLLM 3.3bpw", short: "3.3bpw", family: "era", kind: "export", disk: 21.7, diskBytes: 23_295_227_252, gpu: 14.38, kl: 0.082364, chatKl: 0.069777, note: "manifest efee59b2 · 3.3030 bpw" },
  { id: "e42", name: "EraLLM 4.2bpw", short: "4.2bpw", family: "era", kind: "export", disk: 27.85, diskBytes: 29_898_511_968, gpu: 18.14, kl: 0.047462, chatKl: 0.035512, note: "manifest fc16d853 · 4.2401 bpw" },
  { id: "e51", name: "EraLLM 5.1bpw", short: "5.1bpw", family: "era", kind: "export", disk: 33.48, diskBytes: 35_950_254_033, gpu: 21.39, kl: 0.03372, chatKl: 0.024894, note: "manifest a7cb3b23 · 5.0988 bpw" },
  { id: "e61", name: "EraLLM 6.1bpw", short: "6.1bpw", family: "era", kind: "export", disk: 40.33, diskBytes: 43_308_446_993, gpu: 25.86, kl: 0.026333, chatKl: 0.017965, note: "manifest 78351087 · 6.1430 bpw" },
  { id: "udq2", name: "Unsloth UD-Q2_K_XL", short: "UD-Q2_K_XL", family: "ud", kind: "baseline", disk: 25.78, diskBytes: 27_681_796_384, gpu: null, kl: 0.12131, chatKl: 0.089428 },
  { id: "udq3", name: "Unsloth UD-Q3_K_XL", short: "UD-Q3_K_XL", family: "ud", kind: "baseline", disk: 28.76, diskBytes: 30_881_001_760, gpu: null, kl: 0.073906, chatKl: 0.054353 },
  { id: "udq4", name: "Unsloth UD-Q4_K_XL", short: "UD-Q4_K_XL", family: "ud", kind: "baseline", disk: 33.75, diskBytes: 36_239_364_384, gpu: null, kl: 0.050064, chatKl: 0.033355 },
  { id: "udq5", name: "Unsloth UD-Q5_K_XL", short: "UD-Q5_K_XL", family: "ud", kind: "baseline", disk: 40.23, diskBytes: 43_198_980_896, gpu: null, kl: 0.035162, chatKl: 0.024083 },
  { id: "udq6", name: "Unsloth UD-Q6_K_XL", short: "UD-Q6_K_XL", family: "ud", kind: "baseline", disk: 48.63, diskBytes: 52_211_487_008, gpu: null, kl: 0.029554, chatKl: 0.02059 },
  { id: "x317", name: "ExLlamaV3 3.17bpw", short: "EXL3 3.17", family: "exl3", kind: "baseline", disk: 34.13, diskBytes: 36_643_041_437, gpu: null, kl: 0.119544, chatKl: 0.083386, note: "CUDA only" },
  { id: "x365", name: "ExLlamaV3 3.65bpw", short: "EXL3 3.65", family: "exl3", kind: "baseline", disk: 36.06, diskBytes: 38_719_879_112, gpu: null, kl: 0.078193, chatKl: 0.0531, note: "CUDA only" },
  { id: "x417", name: "ExLlamaV3 4.17bpw", short: "EXL3 4.17", family: "exl3", kind: "baseline", disk: 38.28, diskBytes: 41_099_223_994, gpu: 17.85, kl: 0.056493, chatKl: 0.038452, note: "CUDA only" },
  { id: "x513", name: "ExLlamaV3 5.13bpw", short: "EXL3 5.13", family: "exl3", kind: "baseline", disk: 42.1, diskBytes: 45_207_908_001, gpu: null, kl: 0.035115, chatKl: 0.023511, note: "CUDA only" },
  { id: "x608", name: "ExLlamaV3 6.08bpw", short: "EXL3 6.08", family: "exl3", kind: "baseline", disk: 46.06, diskBytes: 49_451_190_205, gpu: 25.42, kl: 0.027825, chatKl: 0.018724, note: "CUDA only" },
  { id: "ista_iq3xxs_q8ng", name: "ISTA GSQ-RCO IQ3_XXS", short: "ISTA IQ3_XXS", family: "ista", kind: "baseline", disk: 34.74, diskBytes: 37_298_401_760, gpu: 14.47, kl: 0.166718, chatKl: 0.117557, note: "includes a 20.27 GiB Q8_0 ngram table" },
  { id: "ista_q3k_q8ng", name: "ISTA GSQ-RCO Q3_K", short: "ISTA Q3_K", family: "ista", kind: "baseline", disk: 35.74, diskBytes: 38_375_223_776, gpu: 15.47, kl: 0.159394, chatKl: 0.109373, note: "includes a 20.27 GiB Q8_0 ngram table" },
  { id: "ista_q3kxl_q8ng", name: "ISTA GSQ-RCO Q3_K_XL", short: "ISTA Q3_K_XL", family: "ista", kind: "baseline", disk: 37.75, diskBytes: 40_533_193_184, gpu: 17.48, kl: 0.099429, chatKl: 0.069062, note: "includes a 20.27 GiB Q8_0 ngram table" },
  { id: "ista_q4ks_q8ng", name: "ISTA GSQ-RCO Q4_K_S", short: "ISTA Q4_K_S", family: "ista", kind: "baseline", disk: 39.75, diskBytes: 42_684_871_136, gpu: 19.49, kl: 0.06383, chatKl: 0.044202, note: "includes a 20.27 GiB Q8_0 ngram table" },
  { id: "q2k", name: "GGUF Q2_K", short: "Q2_K", family: "ggml", kind: "baseline", disk: 25.95, diskBytes: 27_864_673_920, gpu: null, kl: 0.240409, chatKl: 0.183022 },
  { id: "q4km", name: "GGUF Q4_K_M", short: "Q4_K_M", family: "ggml", kind: "baseline", disk: 33.54, gpu: null, kl: 0.093589, chatKl: 0.085815, note: "34.74 GiB with its MTP head" },
  { id: "q8_0", name: "GGUF Q8_0", short: "Q8_0", family: "ggml", kind: "baseline", disk: 55.87, diskBytes: 59_993_231_392, gpu: null, kl: 0.02719, chatKl: 0.01784 },
];

/** Headline checkpoint for the hero and page metadata. */
export const HEADLINE = points.find((p) => p.id === "e42")!;
/** Task-accuracy protocol. */
export const EVALSCOPE = { version: "1.15.1", items: "16,551" } as const;
/** Task-accuracy panel stays hidden until the 32k-cap re-run lands for the exports, baselines and uncapped BF16. */
export const SHOW_EVALSCOPE_PANEL = false;
/** Fixed decimals for GiB values on the page. */
export const gib = (n: number) => n.toFixed(2);

export interface Delta {
  versus: string;
  /** Public 530k KL change, percent (negative = lower KL than `versus`). */
  klDeltaPct: number;
  /** Chat 152i macro KL change, percent. */
  chatDeltaPct: number;
  /** True when the Chat 95% CI ratio straddles 1.0. */
  chatTie?: boolean;
  diskSavedGib: number;
}

export interface Comparison extends Delta {
  id: string;
  status: string;
  /** 95% CI of the Public KL ratio (EraLLM / versus), 92-chunk stratified paired bootstrap. */
  klCi95: [number, number];
  /** 95% CI of the Chat macro KL ratio. */
  chatCi95: [number, number];
  secondary?: Delta;
  detail?: string;
}

/** Published deltas, as stated in metrics.json (rounded there, not recomputed here). */
export const comparisons: Record<string, Comparison> = {
  e33: { id: "e33", status: "Exported checkpoint · manifest efee59b2 · HuggingFace: erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw", versus: "q4km", klDeltaPct: -12.0, klCi95: [0.8649, 0.8971], chatDeltaPct: -18.7, chatCi95: [0.7633, 0.8712], diskSavedGib: 11.84, detail: "Measured rate 3.3030 bpw. 13.04 GiB smaller than Q4_K_M with its MTP head." },
  e42: { id: "e42", status: "Exported checkpoint · manifest fc16d853 · HuggingFace: erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw", versus: "udq4", klDeltaPct: -5.2, klCi95: [0.9374, 0.9586], chatDeltaPct: 6.5, chatCi95: [1.0233, 1.1116], diskSavedGib: 5.91, secondary: { versus: "x417", klDeltaPct: -16.0, chatDeltaPct: -7.6, diskSavedGib: 10.43 }, detail: "Measured rate 4.2401 bpw. Chat 152i macro KL is 6.5% higher than UD-Q4_K_XL (0.035512 vs 0.033355), outside the 95% CI." },
  e51: { id: "e51", status: "Exported checkpoint · manifest a7cb3b23 · HuggingFace: erallm-dev/Qwen4-35B-A3B-EraLLM-5.1bpw", versus: "udq4", klDeltaPct: -32.6, klCi95: [0.6652, 0.6815], chatDeltaPct: -25.4, chatCi95: [0.7101, 0.7813], diskSavedGib: 0.27, secondary: { versus: "x417", klDeltaPct: -40.3, chatDeltaPct: -35.3, diskSavedGib: 4.8 }, detail: "Measured rate 5.0988 bpw. Iso-disk with UD-Q4_K_XL. The highest-fidelity export that runs on one 24 GiB RTX 4090 (21.83 GiB peak VRAM with a 4K prompt)." },
  e61: { id: "e61", status: "Exported checkpoint · manifest 78351087 · HuggingFace: erallm-dev/Qwen4-35B-A3B-EraLLM-6.1bpw", versus: "x608", klDeltaPct: -5.4, klCi95: [0.9358, 0.9568], chatDeltaPct: -4.1, chatCi95: [0.9112, 1.0055], chatTie: true, diskSavedGib: 5.72, secondary: { versus: "q8_0", klDeltaPct: -3.2, chatDeltaPct: 0.7, chatTie: true, diskSavedGib: 15.54 }, detail: "Measured rate 6.1430 bpw. Chat 152i ties ExLlamaV3 6.08bpw and Q8_0 within the 95% CI." },
};

/**
 * Memory peaks per exported checkpoint, grouped by base checkpoint so later base models slot in as new groups.
 * gpuPeak4k: RTX 4090 total peak VRAM with a 4K prompt, erallm v0.2.0. null: not runnable on 24 GiB.
 * macRss: Apple M4 Max peak RSS of the prior checkpoint of the same size class (historical). null: pending.
 * role: one-line positioning shown next to the rate.
 * gpuFloor / macFloor: capacity floor used when the peak is null (non-PLE weights in GiB; stated minimum Mac GB).
 */
export interface FitEntry {
  rate: string;
  kl: number;
  gpuPeak4k: number | null;
  macRss: number | null;
  gpuFloor?: number;
  macFloor?: number;
  role?: string;
}
export const fitGroups: { base: string; entries: FitEntry[] }[] = [
  {
    base: BASE,
    entries: [
      { rate: "3.3bpw", kl: 0.082364, gpuPeak4k: 14.83, macRss: 23.1, role: "smallest footprint" },
      { rate: "4.2bpw", kl: 0.047462, gpuPeak4k: 18.51, macRss: 29.0, role: "speed sweet spot" },
      { rate: "5.1bpw", kl: 0.03372, gpuPeak4k: 21.83, macRss: null, macFloor: 48, role: "max fidelity on 24 GB" },
      { rate: "6.1bpw", kl: 0.026333, gpuPeak4k: null, macRss: null, gpuFloor: 25.86, macFloor: 64, role: "highest fidelity, 32 GB+" },
    ],
  },
];

/** RTX 4090, erallm v0.3.0 (93ac691), 40 layers on GPU, --speculative off, mean of 2 warm reps, 128 generated tokens. */
export const rtx4090Rows = [
  { name: "EraLLM 3.3bpw", family: "era" as Family, prefill512: 11503.0, prefill4k: 12509.5, text512: 215.6, code512: 214.8, text4k: 206.0, vram: 14.51, vram4k: 14.83 },
  { name: "EraLLM 4.2bpw", family: "era" as Family, prefill512: 11023.9, prefill4k: 12535.1, text512: 213.2, code512: 213.7, text4k: 204.4, vram: 18.18, vram4k: 18.51 },
  { name: "EraLLM 5.1bpw", family: "era" as Family, prefill512: 8525.6, prefill4k: 9958.9, text512: 147.3, code512: 147.1, text4k: 142.9, vram: 21.5, vram4k: 21.83 },
];
/** Exported checkpoints with no RTX 4090 measurement, and why. Capacity only: no throughput or VRAM claim. */
export const rtx4090Unsupported = [
  { name: "EraLLM 6.1bpw", reason: "25.86 GiB of non-PLE shards exceed the 24 GiB card; erallm check passes. Needs a 32 GB+ GPU." },
];

/** Apple M4 Max, historical: prior checkpoints of the same size class, not the v2 exports. v2 Metal re-benchmark pending. */
export const m4MaxRatios = [
  { label: "Decode vs llama.cpp, MTP on", x: 1.82 },
  { label: "Decode vs mlx, MTP on", x: 1.68 },
  { label: "4K end-to-end vs llama.cpp", x: 1.27 },
  { label: "Decode vs llama.cpp, MTP off", x: 1.19 },
  { label: "4K end-to-end vs mlx", x: 1.08 },
];

/**
 * Rows of the EvalScope chart, top to bottom. score: key into `evalscope` rows for measured systems, null while
 * pending. Add a row here when a new checkpoint is scheduled; it renders as pending until its scores exist.
 */
export const evalscopeSystems: { id: string; name: string; note: string; kind: "reference" | "era" | "baseline" }[] = [
  { id: "bf16", name: BASE, note: "BF16 reference", kind: "reference" },
  ...RATES.map((r) => ({ id: `e${r.replace(".", "").replace("bpw", "")}`, name: ckptName(r), note: "", kind: "era" as const })),
  // Baselines from the KL comparison at a similar size. No published per-benchmark scores exist for them
  // (checked 2026-12-09: unsloth/Qwen4-35B-A3B-GGUF, turboderp/Qwen4-35B-A3B-exl3, ggml-org/Qwen4-35B-A3B-GGUF).
  ...["udq4", "x417", "q4km"].map((id) => ({ id, name: points.find((p) => p.id === id)!.name, note: "", kind: "baseline" as const })),
];

// Full BF16 reference run, temperature=0. Thinking rows use an 8,192-token cap, non-thinking rows 1,024.
export const evalscope = [
  { bench: "GPQA Diamond", bf16: "71.7", items: "198", protocol: "thinking, 8k cap" },
  { bench: "MATH-500", bf16: "97.0", items: "500", protocol: "thinking, 8k cap" },
  { bench: "LiveCodeBench v5", bf16: "65.8", items: "880", protocol: "thinking, 8k cap" },
  { bench: "MMLU-Pro", bf16: "77.1", items: "12,032", protocol: "non-thinking" },
  { bench: "IFEval", bf16: "78.4", items: "541", protocol: "non-thinking" },
  { bench: "Global-MMLU-Lite", bf16: "79.6", items: "2,400", protocol: "6 langs, non-thinking" },
];

export const familyLabel: Record<Family, string> = {
  era: "EraLLM",
  ud: "Unsloth Dynamic",
  exl3: "ExLlamaV3",
  ista: "ISTA GSQ-RCO",
  ggml: "GGUF",
};
