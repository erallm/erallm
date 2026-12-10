import { EVALSCOPE, REPO, SHOW_EVALSCOPE_PANEL, VERSION, evalscope, evalscopeSystems, m4MaxRatios, rtx4090Rows } from "../data/metrics";

const fmt = (v: number | null) => (v == null ? "n/a" : v.toFixed(1));

export function Rtx4090() {
  return (
    <div className="panel">
      <div className="hw__head">
        <h3>NVIDIA RTX 4090 · 24 GiB</h3>
        <span className="kicker">final exports</span>
      </div>
      <div className="scroll">
        <table className="tbl">
          <caption className="sr-only">RTX 4090 decode throughput by prompt and peak VRAM</caption>
          <thead>
            <tr><th scope="col">Decode tok/s</th><th scope="col">512 text</th><th scope="col">512 code</th><th scope="col">4K text</th><th scope="col">Peak GiB, 512</th></tr>
          </thead>
          <tbody>
            {rtx4090Rows.map((r) => (
              <tr key={r.name}>
                <td className={r.family === "era" ? "era" : undefined}>{r.name}{r.flag ? <sup>b</sup> : null}</td>
                <td>{fmt(r.text512)}</td><td>{fmt(r.code512)}</td><td>{fmt(r.text4k)}</td><td>{r.vram.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="fine hw__note">
        Mean of 2 warm runs, 128 generated tokens; 128-token greedy output parity passes on text and code. Peak VRAM is with a 512-token prompt. <sup>b</sup> llama.cpp with 4
        MoE layers on CPU (<code>-ncmoe 4</code>); full GPU offload runs out of memory at a 23.53 GiB peak. ExLlamaV3 4.17bpw is a
        speed reference at a different fidelity, not an equal-quality match.
      </p>
    </div>
  );
}

export function M4Max() {
  return (
    <div className="panel">
      <div className="hw__head">
        <h3>Apple M4 Max</h3>
        <span className="kicker">prior checkpoints</span>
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
        <div><dt>Peak RSS, 3.3 / 4.2</dt><dd>23.1 / 29.0 GiB</dd></div>
        <div><dt>Needle at 128K</dt><dd>12 / 12</dd></div>
        <div><dt>mlx prefill lead</dt><dd>16–25%</dd></div>
      </dl>
      <p className="fine hw__note">
        Minimum unified memory: 32 GB for 3.3bpw, more than 32 GB (36, 48 or 64 GB) for 4.2bpw; 24 GB is too tight for either.
        Prior release checkpoints of the same size class, interleaved 12-arm ABBA runs; the final-export re-benchmark is pending.
        Bars run from 0 to 2×, the tick marks parity. MTP is multi-token prediction.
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
  { s: "Format", state: "done", label: "done", t: "Format and exports", d: "Format contract, conformance vectors, GPU-free CI, frozen 4.2bpw and 3.3bpw exports." },
  { s: "Phase 2", state: "done", label: "done", t: "Quantizer", d: "erallm-quant cutover, 0-diff against the frozen exports on both rates." },
  { s: "Phase 1", state: "done", label: "done", t: "Runtime", d: "erallm run, serve, bench and check on CUDA and Metal, reading native v1 checkpoints." },
  { s: "Measure", state: "planned", label: "pending", t: "EvalScope and M4 Max", d: "EvalScope 1.15.1 on both exports and three baselines, M4 Max re-benchmark on the final checkpoints." },
  { s: "Launch", state: "done", label: `${VERSION} live`, t: "Public release", d: "GitHub Releases (macOS Metal and Linux binaries), crates.io, PyPI and verified HuggingFace checkpoints (4.2bpw, 3.3bpw)." },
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
  ["What does mean KL divergence measure here?", "Each checkpoint scores the same 530k tokens (1,038 sequences of 512 tokens). At every position its next-token distribution is compared with the BF16 reference over the reference's top 256 tokens, and the KL divergence is averaged. Lower means closer to BF16. Domain splits are WikiText-2, FLORES 7-lang and FLORES zh."],
  ["Which numbers come from the final checkpoints?", "Fidelity and RTX 4090 speed for 4.2bpw and 3.3bpw were measured on the frozen exports with zero overrides. The native v1 exports are their repackaging, manifests ce52126f and 6931dcaa: only headers were rewritten, and the tensor payload was verified byte-identical. The 3.7bpw and 4.55bpw points are exported-equivalent sweeps on a cached pool. Apple M4 Max ratios come from prior checkpoints of the same size class."],
  ["Are the baseline comparisons fair?", "All KL points share one token set and one scoring rule. UD-Q4_K_XL and UD-Q5_K_XL needed partial CPU offload on 24 GiB for the KL run, which does not change their outputs. ExLlamaV3 4.17bpw is a speed reference at a different fidelity."],
  ["Which differences are statistically significant?", "Against UD-Q4_K_XL, 4.2bpw is lower by 5.38% overall, 6.47% on WikiText-2 and 4.03% on FLORES 7-lang, all significant. On FLORES zh there is no statistically significant difference (−0.36%). The 4.55bpw sweep is 13.95% lower, 95% CI −14.70% to −13.17%."],
  ["What is not measured yet?", "Task accuracy (EvalScope 1.15.1, pending full re-run with a wider reasoning cap on both exports and baselines), Apple M4 Max speed on the final exports, and any GPU other than RTX 4090 and M4 Max. Bits per weight are 8 × (shard bytes + PLE bytes) / 56,376,690,595 parameters: 4.2401 and 3.3030. Disk GiB counts the whole checkpoint directory: 27.85 and 21.70 GiB."],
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
