// Single source of truth for every number on erallm.dev.
// Values are copied from the verified v4 metrics packet (2026-12-08). Keep README.md,
// public/llms.txt and docs/hf_model_cards/ in sync when anything here changes.

export type Family = "era" | "ud" | "exl3" | "ggml" | "ista";
export type Kind = "export" | "sweep" | "baseline";

export interface Point {
  id: string;
  name: string;
  short: string;
  family: Family;
  kind: Kind;
  /** Disk footprint of all runnable weights, GiB. */
  disk: number;
  /** Weights without the PLE table (non-PLE shards), GiB. null when not in the evidence. */
  gpu: number | null;
  /** Mean KL divergence vs the BF16 reference over 530k tokens. */
  kl: number;
  /** Next-token argmax agreement with the reference, percent. */
  top1: number;
  note?: string;
}

/** Date of the verified metrics packet every number below comes from. */
export const METRICS_DATE = "2026-12-08";
/** Last content change of the page (JSON-LD dateModified, sitemap lastmod). */
export const PAGE_DATE = "2026-12-10";
export const TOKENS = { total: "530k", sequences: 1038, length: 512 };
export const PARAMS = 56_376_690_595;
/** Manifest SHA-256 prefixes of the published native v1 checkpoints. */
export const MANIFESTS = { "4.2bpw": "ce52126f", "3.3bpw": "6931dcaa" } as const;
export const BASE = "Qwen4-35B-A3B";
export const HF_ORG = "erallm-dev";
/** Published checkpoint name, one HuggingFace repository per published rate: <base>-EraLLM-<rate>. */
export const ckptName = (rate: string, base: string = BASE) => `${base}-EraLLM-${rate}`;
export const hfRepo = (rate: string, base: string = BASE) => `${HF_ORG}/${ckptName(rate, base)}`;
export const hfRepoUrl = (rate: string) => `https://huggingface.co/${HF_ORG}/${ckptName(rate)}`;
export const HF_COLLECTION = "https://huggingface.co/collections/erallm-dev/qwen4-35b-a3b-erallm-6b18bc2590b458908b93f589";
export const REPO = "https://github.com/erallm/erallm";
/** Current published release tag across GitHub Releases, crates.io and PyPI. */
export const VERSION = "v0.1.2";
export const RELEASE_URL = `${REPO}/releases/tag/${VERSION}`;
export const CRATES_URL = "https://crates.io/crates/erallm";
export const PYPI_URL = "https://pypi.org/project/erallm/";
export const SITE = "https://erallm.dev";

export const points: Point[] = [
  { id: "e33", name: "EraLLM 3.3bpw", short: "3.3bpw", family: "era", kind: "export", disk: 21.7, gpu: 14.38, kl: 0.079905, top1: 87.84, note: "manifest 6931dcaa" },
  { id: "e37", name: "EraLLM 3.7bpw†", short: "3.7bpw†", family: "era", kind: "sweep", disk: 24.37, gpu: 17.05, kl: 0.058042, top1: 89.51, note: "sweep point" },
  { id: "e42", name: "EraLLM 4.2bpw", short: "4.2bpw", family: "era", kind: "export", disk: 27.85, gpu: 18.14, kl: 0.049016, top1: 90.3, note: "manifest ce52126f" },
  { id: "e455", name: "EraLLM 4.55bpw†", short: "4.55bpw†", family: "era", kind: "sweep", disk: 29.88, gpu: 20.17, kl: 0.044576, top1: 90.69, note: "sweep point" },
  { id: "udq2", name: "Unsloth UD-Q2_K_XL", short: "UD-Q2_K_XL", family: "ud", kind: "baseline", disk: 25.78, gpu: 15.05, kl: 0.116524, top1: 84.66 },
  { id: "udq3", name: "Unsloth UD-Q3_K_XL", short: "UD-Q3_K_XL", family: "ud", kind: "baseline", disk: 28.76, gpu: 18.03, kl: 0.073044, top1: 87.73 },
  { id: "udq4", name: "Unsloth UD-Q4_K_XL", short: "UD-Q4_K_XL", family: "ud", kind: "baseline", disk: 35.62, gpu: 23.02, kl: 0.051801, top1: 89.78, note: "KL at ngl 36; full offload OOM on 24 GiB" },
  { id: "udq5", name: "Unsloth UD-Q5_K_XL", short: "UD-Q5_K_XL", family: "ud", kind: "baseline", disk: 40.23, gpu: 25.93, kl: 0.041363, top1: 90.87, note: "KL at ngl 28 (CPU offload)" },
  { id: "x417", name: "ExLlamaV3 4.17bpw", short: "ExLlamaV3 4.17", family: "exl3", kind: "baseline", disk: 38.28, gpu: 19.2, kl: 0.057604, top1: 89.05, note: "CUDA only" },
  { id: "x608", name: "ExLlamaV3 6.08bpw", short: "ExLlamaV3 6.08", family: "exl3", kind: "baseline", disk: 46.05, gpu: null, kl: 0.035567, top1: 91.47, note: "CUDA only" },
  { id: "q4km", name: "ggml Q4_K_M", short: "Q4_K_M", family: "ggml", kind: "baseline", disk: 34.74, gpu: 22.8, kl: 0.090807, top1: 86.53 },
  { id: "ista", name: "ISTA IQ3_XXS", short: "ISTA IQ3_XXS", family: "ista", kind: "baseline", disk: 52.61, gpu: 14.46, kl: 0.157924, top1: 82.73, note: "uncompressed 38 GiB PLE table" },
];

/** Headline checkpoint for the hero and page metadata. */
export const HEADLINE = points.find((p) => p.id === "e42")!;
/** Task-accuracy protocol. */
export const EVALSCOPE = { version: "1.15.1", items: "16,551" } as const;
/** Task-accuracy panel stays hidden until the 32k-cap re-run lands for both exports, three baselines and uncapped BF16. */
export const SHOW_EVALSCOPE_PANEL = false;
/** Fixed decimals for GiB values on the page. */
export const gib = (n: number) => n.toFixed(2);

export interface Comparison {
  id: string;
  status: string;
  versus: string;
  klDeltaPct: number;
  ci95?: [number, number];
  diskSavedGib: number;
  detail?: string;
}

/** Published deltas, as stated in the evidence (rounded there, not recomputed here). */
export const comparisons: Record<string, Comparison> = {
  e33: { id: "e33", status: "Exported checkpoint · manifest 6931dcaa · HuggingFace: erallm-dev/Qwen4-35B-A3B-EraLLM-3.3bpw", versus: "q4km", klDeltaPct: -12.01, diskSavedGib: 13.04, detail: "Measured rate 3.3030 bpw." },
  e37: { id: "e37", status: "Sweep point · exported-equivalent, not an exported checkpoint", versus: "udq3", klDeltaPct: -20.54, diskSavedGib: 4.39, detail: "vs UD-Q2_K_XL: −50.19% KL." },
  e42: { id: "e42", status: "Exported checkpoint · manifest ce52126f · HuggingFace: erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw", versus: "udq4", klDeltaPct: -5.38, diskSavedGib: 7.77, detail: "Per domain: WikiText-2 −6.47%, FLORES 7-lang −4.03%, FLORES zh −0.36% (not significant)." },
  e455: { id: "e455", status: "Sweep point · exported-equivalent, not an exported checkpoint", versus: "udq4", klDeltaPct: -13.95, ci95: [-14.7, -13.17], diskSavedGib: 5.74 },
};

/**
 * Measured memory peaks per published checkpoint, grouped by base checkpoint so later base models
 * slot in as new groups. gpuPeak4k: RTX 4090 peak VRAM with a 4K prompt (final exports).
 * macRss: Apple M4 Max peak RSS of the prior release checkpoint of the same size class.
 */
export interface FitEntry { rate: string; kl: number; gpuPeak4k: number; macRss: number }
export const fitGroups: { base: string; entries: FitEntry[] }[] = [
  {
    base: BASE,
    entries: [
      { rate: "4.2bpw", kl: 0.049016, gpuPeak4k: 18.94, macRss: 29.0 },
      { rate: "3.3bpw", kl: 0.079905, gpuPeak4k: 15.48, macRss: 23.1 },
    ],
  },
];

export const rtx4090Rows = [
  { name: "EraLLM 4.2bpw", family: "era" as Family, text512: 214.0, code512: 214.5, text4k: 204.8, vram: 18.62 },
  { name: "EraLLM 3.3bpw", family: "era" as Family, text512: 216.2, code512: 217.5, text4k: 207.2, vram: 15.16 },
  { name: "ExLlamaV3 4.17bpw", family: "exl3" as Family, text512: 172.1, code512: 172.0, text4k: 167.0, vram: 20.79 },
  { name: "llama.cpp UD-Q4_K_XL", family: "ud" as Family, text512: 126.2, code512: null, text4k: null, vram: 21.88, flag: "-ncmoe 4" },
];

/** Apple M4 Max, prior release checkpoints of the same size class (not the final exports). */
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
  { id: "e42", name: ckptName("4.2bpw"), note: "", kind: "era" },
  { id: "e33", name: ckptName("3.3bpw"), note: "", kind: "era" },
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
  ud: "Unsloth UD",
  exl3: "ExLlamaV3",
  ggml: "ggml",
  ista: "ISTA",
};
