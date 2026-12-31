import { EVALSCOPE, RELEASE_PLATFORMS, REPO, RTX4090_MEASURED, SHOW_EVALSCOPE_PANEL, VERSION, evalscope, evalscopeSystems, fitGroups, m4MaxRatios, rtx4090Rows, rtx4090Unsupported } from "../data/metrics";

const thousands = (v: number) => `${(v / 1000).toFixed(1)}k`;
const macRss = (rate: string) => fitGroups.flatMap((g) => g.entries).find((e) => e.rate === rate)?.macRss;
const rssText = (["3.3bpw", "4.2bpw"] as const).map((r) => macRss(r)?.toFixed(1) ?? "n/a").join(" / ");

export function Rtx4090() {
  return (
    <div className="panel">
      <div className="hw__head">
        <h3>NVIDIA RTX 4090 · 24 GiB</h3>
        <span className="kicker">erallm {RTX4090_MEASURED.version} ({RTX4090_MEASURED.git}) · exported checkpoints</span>
      </div>
      <div className="scroll">
        <table className="tbl">
          <caption className="sr-only">RTX 4090 prefill and decode throughput in tokens per second, and total peak VRAM, erallm {RTX4090_MEASURED.version}</caption>
          <thead>
            <tr>
              <th scope="col">tok/s</th><th scope="col">Prefill 512</th><th scope="col">Prefill 4K</th>
              <th scope="col">Decode 512 text</th><th scope="col">512 code</th><th scope="col">4K text</th><th scope="col">Peak GiB, 512</th>
            </tr>
          </thead>
          <tbody>
            {rtx4090Rows.map((r) => (
              <tr key={r.name}>
                <td className={r.family === "era" ? "era" : undefined}>{r.name}</td>
                <td>{thousands(r.prefill512)}</td><td>{thousands(r.prefill4k)}</td>
                <td>{r.text512.toFixed(1)}</td><td>{r.code512.toFixed(1)}</td><td>{r.text4k.toFixed(1)}</td><td>{r.vram.toFixed(2)}</td>
              </tr>
            ))}
            {rtx4090Unsupported.map((r) => (
              <tr key={r.name} className="is-unsupported">
                <td className="era">{r.name}</td>
                <td colSpan={6} className="pending">unsupported on 24 GiB · {r.reason}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="fine hw__note">
        erallm {RTX4090_MEASURED.version} ({RTX4090_MEASURED.git}), all 40 layers on GPU, <code>--speculative off</code>, mean of 2 warm runs, 128 generated tokens.
        Peak VRAM is the nvidia-smi total with a 512-token prompt; with a 4K prompt it is 14.83 GiB (3.3bpw), 18.51 GiB (4.2bpw)
        and 21.83 GiB (5.1bpw).
        No baseline runtime was re-measured with {RTX4090_MEASURED.version}, so this table carries no cross-runtime speed claim.
      </p>
    </div>
  );
}

export function M4Max() {
  return (
    <div className="panel">
      <div className="hw__head">
        <h3>Apple M4 Max</h3>
        <span className="kicker">historical · prior checkpoints</span>
      </div>
      <div className="ratios">
        {m4MaxRatios.map((r) => (
          <div className="ratio" key={r.label}>
            <span>{r.label}</span>
            <svg viewBox="0 0 200 10" preserveAspectRatio="none" aria-hidden="true">
              <rect className="r-base" x="0" y="4" width="200" height="2" />
              <rect className="r-bar" x="0" y="0" width={(r.x / 2) * 200} height="10" />
              <rect fill="#0B1220" x="99.5" y="0" width="1" height="10" />
            </svg>
            <b>{r.x.toFixed(2)}×</b>
          </div>
        ))}
      </div>
      <dl className="facts">
        <div><dt>Peak RSS, 3.3 / 4.2 (prior)</dt><dd>{rssText} GiB</dd></div>
        <div><dt>5.1 / 6.1bpw</dt><dd>≥48 / ≥64 GB, pending</dd></div>
        <div><dt>v2 Metal re-benchmark</dt><dd>pending</dd></div>
      </dl>
      <p className="fine hw__note">
        Historical reference: ratios and peak RSS come from prior release checkpoints of the same size class as 3.3bpw and
        4.2bpw, measured with interleaved 12-arm ABBA runs, not from the v2 exports. 5.1bpw needs at least 48 GB and 6.1bpw at
        least 64 GB of unified memory; neither has a Mac measurement yet. Bars run from 0 to 2×, the tick marks parity. MTP is multi-token prediction.
      </p>
    </div>
  );
}

export function Layers() {
  const rows: [string, string][] = [
    ["format/", "Checkpoint contract, immutable codec tables and conformance vectors. Rust and Python erallm-format."],
    ["quant/", "Encodes a reference checkpoint by a reproducible recipe. erallm-quant run --bpw <float>."],
    ["runtime/", "Native Rust execution on CUDA and Metal. The erallm binary."],
    ["eval/", "Evaluation protocol and statistics scaffolding. Systems plug in through a CLI and file seam."],
  ];
  return (
    <div className="panel layers">
      <table className="tbl">
        <caption>Repository layers</caption>
        <tbody>
          {rows.map(([k, v]) => (
            <tr key={k}><td><code>{k}</code></td><td>{v}</td></tr>
          ))}
        </tbody>
      </table>
      <p className="fine hw__note">
        Quantization and runtime never import each other. The only handoff is a checkpoint on disk. GPU-free CI checks manifest, Q4PLES1
        container and codebook-digest conformance across Python and Rust on x86_64 Linux, arm64 Linux and arm64 macOS. Decoded FP32
        weight conformance vectors are planned.
      </p>
    </div>
  );
}

type StepState = "done" | "active" | "planned";
const steps: { s: string; state: StepState; label: string; t: string; d: string }[] = [
  { s: "Format", state: "done", label: "done", t: "Format and exports", d: "Format contract, conformance vectors, GPU-free CI, exported 3.3bpw, 4.2bpw, 5.1bpw and 6.1bpw checkpoints." },
  { s: "Phase 2", state: "done", label: "done", t: "Quantizer", d: "erallm-quant cutover, 0-diff against the frozen 3.3bpw and 4.2bpw reference exports." },
  { s: "Phase 1", state: "done", label: "done", t: "Runtime", d: "erallm run, serve, bench and check on CUDA and Metal, reading native v1 checkpoints." },
  { s: "Measure", state: "planned", label: "partial", t: "EvalScope and M4 Max", d: "5-benchmark paired EvalScope 1.15.1 (n=4,958, 8 models, all 28 pairs statistically tied at p >= 0.0829) published in metrics.json and README. Full 16,551-item suite (MMLU-Pro, LiveCodeBench v5, paired BF16) and v2 M4 Max re-benchmark pending." },
  { s: "Launch", state: "done", label: `${VERSION} live`, t: "Public release", d: `GitHub Releases (${RELEASE_PLATFORMS} binaries), crates.io, PyPI and verified HuggingFace checkpoints (3.3bpw, 4.2bpw, 5.1bpw, 6.1bpw).` },
];

// One block per benchmark: BF16 measured, EraLLM rows reserved until the run lands. Same visual language as the M4 Max
// ratio bars: label column, thin track, mono value. Bars are sized with SVG attributes (CSP: no inline styles).
function EvsBlock({ bench, bf16, items, protocol }: { bench: string; bf16: number; items: string; protocol: string }) {
  return (
    <div className="evb">
      <div className="evb__head">
        <h4 className="evb__name">{bench}</h4>
        <span className="evb__tag">{items} · {protocol}</span>
      </div>
      {evalscopeSystems.map((r) => {
        const v = r.kind === "reference" ? bf16 : null;
        return (
          <div key={r.id} className={`evb__row is-${r.kind}`}>
            <span className="evb__lbl">{r.name}{r.note ? <i>{r.note}</i> : null}</span>
            <svg viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true">
              {v == null ? (
                <rect className="evb__slot" x="0.5" y="0.5" width="99" height="7" rx="1" />
              ) : (
                <>
                  <rect className="evb__track" x="0" y="0" width="100" height="8" rx="1" />
                  <rect className="evb__bar" x="0" y="0" width={v} height="8" rx="1" />
                </>
              )}
            </svg>
            <span className="evb__val">{v == null ? "pending" : v.toFixed(1)}</span>
          </div>
        );
      })}
    </div>
  );
}

export function NextSteps() {
  return (
    <>
      <ol className="road">
        {steps.map((r) => (
          <li key={r.s} className={`road__step is-${r.state}`}>
            <span className="road__dot" aria-hidden="true" />
            <span className="road__s">{r.s} <span className="road__state">{r.label}</span></span>
            <h3>{r.t}</h3>
            <p>{r.d}</p>
          </li>
        ))}
      </ol>
      {SHOW_EVALSCOPE_PANEL ? (
        <div className="panel evs">
          <div className="hw__head">
            <h3>Task accuracy · EvalScope {EVALSCOPE.version}</h3>
            <span className="kicker">{EVALSCOPE.items} items · BF16 measured</span>
          </div>
          <div className="evs__legend" aria-hidden="true">
            <span className="is-bf16">Measured</span>
            <span className="is-era">EraLLM, pending</span>
            <span className="is-baseline">Baseline, pending</span>
          </div>
          <div className="evs__grid">
            {evalscope.map((r) => (
              <EvsBlock key={r.bench} bench={r.bench} bf16={Number(r.bf16)} items={r.items} protocol={r.protocol} />
            ))}
          </div>
          <div className="sr-only">
            <table>
              <caption>EvalScope accuracy, percent: BF16 reference measured on {EVALSCOPE.items} items at temperature=0, EraLLM checkpoints and baselines pending</caption>
              <thead>
                <tr><th scope="col">Benchmark</th><th scope="col">Items and protocol</th>{evalscopeSystems.map((r) => <th key={r.id} scope="col">{r.note ? `${r.name}, ${r.note}` : r.name}</th>)}</tr>
              </thead>
              <tbody>
                {evalscope.map((r) => (
                  <tr key={r.bench}><td>{r.bench}</td><td>{r.items} · {r.protocol}</td>{evalscopeSystems.map((x) => <td key={x.id}>{x.kind === "reference" ? r.bf16 : "pending"}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="fine hw__note">
            Accuracy, %; every bar runs from 0 to 100. BF16 reference: Qwen/Qwen4-35B-A3B, {EVALSCOPE.items} items, temperature=0.
            GPQA Diamond, MATH-500 and LiveCodeBench v5 run with thinking on and an 8,192-token cap; MMLU-Pro, IFEval and
            Global-MMLU-Lite run with thinking off and a 1,024-token cap. Under the 8k cap, 21.2% of GPQA Diamond (42/198) and
            20.9% of LiveCodeBench v5 (184/880) hit the token limit before answering, which is why BF16 GPQA Diamond sits below
            Qwen's uncapped official figure. EraLLM and baseline rows stay pending until a pinned re-run with a wider reasoning
            cap, reported as paired delta and flip rate against BF16.
          </p>
        </div>
      ) : null}
      <p className="fine under">Further plans, by status: <a href={`${REPO}/blob/main/ROADMAP.md`}>ROADMAP.md</a>.</p>
    </>
  );
}

const qa = [
  ["What does KL divergence measure here?", "At every scored position, each checkpoint's next-token distribution is compared with base_fp32 (the BF16 weights evaluated in FP32 with TF32 off, hard top-8 routing) over the full vocabulary, reduced in FP64. Public 530k averages over 530,418 tokens (1,038 sequences of 512). Chat 152i scores 330,812 response tokens of 152 chat items and reports the equal-weighted macro average of four task strata: think_long, think_short, cot_nothink and ifeval. Lower means closer to the teacher."],
  ["Which checkpoints and baselines are compared?", "Four exported checkpoints: 3.3bpw (manifest efee59b2), 4.2bpw (fc16d853), 5.1bpw (a7cb3b23) and 6.1bpw (78351087), against 17 baselines from four families: Unsloth Dynamic UD-Q2_K_XL to UD-Q6_K_XL (5), ExLlamaV3 3.17 to 6.08bpw (5), ISTA GSQ-RCO IQ3_XXS, Q3_K, Q3_K_XL and Q4_K_S with a Q8_0 ngram table (4), and GGUF Q2_K, Q4_K_M and Q8_0 (3). Headline pairs: GGUF Q4_K_M for 3.3bpw, UD-Q4_K_XL and ExLlamaV3 4.17bpw for 4.2bpw and 5.1bpw, ExLlamaV3 6.08bpw and Q8_0 for 6.1bpw. All 21 points use the same teacher, tokens and scoring rule; re-scoring UD-Q4_K_XL on a T4 and ExLlamaV3 4.17bpw on an L4 stays within 3.96e-5 KL of the RTX 4090 runs."],
  ["Where does EraLLM not win?", "On Chat 152i, 4.2bpw has 6.5% higher macro KL than UD-Q4_K_XL (0.035512 vs 0.033355, 95% CI ratio 1.023 to 1.112), while it is 5.2% lower on Public 530k (0.047462 vs 0.050064) and 5.91 GiB smaller (27.85 vs 33.75 GiB). At the same disk size, 5.1bpw is 25.4% lower on Chat 152i than UD-Q4_K_XL. On Chat 152i, 6.1bpw ties ExLlamaV3 6.08bpw and Q8_0 within the 95% CI, and two baselines stay undominated on that set: Q8_0 (55.87 GiB) and UD-Q5_K_XL (0.024083 at 40.23 GiB, 3.3% below 5.1bpw and 0.10 GiB smaller than 6.1bpw)."],
  ["Which differences are statistically significant?", "Intervals are 95% paired bootstrap ratios (92 stratified chunks on Public 530k). Public KL: 3.3bpw vs Q4_K_M −12.0% (ratio 0.865 to 0.897), 4.2bpw vs UD-Q4_K_XL −5.2% (0.937 to 0.959), 5.1bpw vs UD-Q4_K_XL −32.6% (0.665 to 0.682), 6.1bpw vs ExLlamaV3 6.08bpw −5.4% (0.936 to 0.957). Chat 152i: 3.3bpw −18.7%, 4.2bpw +6.5%, 5.1bpw −25.4% (0.710 to 0.781), 6.1bpw −4.1% (tie)."],
  ["What is not measured yet?", "Full 6-benchmark EvalScope 1.15.1 (MMLU-Pro 12,032, LiveCodeBench v5 880, and paired BF16 remain pending; the completed 5-benchmark paired matrix across n=4,958 items and 8 models spans 84.59% to 85.24% pooled with all 28 pairs statistically tied at McNemar p >= 0.0829), Apple M4 Max speed on the v2 exports (the M4 Max figures are historical, from prior checkpoints of the same size class), 5.1bpw on any Mac, 6.1bpw on any GPU larger than 24 GiB or any Mac, and erallm speed on every GPU other than RTX 4090. Bits per weight are 8 × (shard bytes + PLE bytes) / 56,376,690,595 parameters: 3.3030, 4.2401, 5.0988 and 6.1430. Disk GiB counts the whole checkpoint directory: 21.70, 27.85, 33.48 and 40.33 GiB."],
] as const;

export function Faq() {
  return (
    <div className="qa">
      {qa.map(([q, a]) => (
        <details key={q}><summary>{q}</summary><p>{a}</p></details>
      ))}
    </div>
  );
}
