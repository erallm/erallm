import "../src/styles/site.css";
import { Footer, Header, Hero } from "../src/components/chrome";
import { Faq, Layers, M4Max, NextSteps, Rtx4090 } from "../src/components/sections";
import { HF_COLLECTION, REPO, hfRepoUrl } from "../src/data/metrics";
import ParetoChart from "../src/islands/ParetoChart" with { island: "visible" };
import FitPicker from "../src/islands/FitPicker" with { island: "visible" };
import CopyButton from "../src/islands/CopyButton" with { island: "visible" };
import Analytics from "../src/islands/Analytics" with { island: "load" };

const BUILD = `# Rust 1.98.1 (rust-toolchain.toml) and uv
git clone ${REPO}
cd erallm
# macOS (Metal) or GPU-free check build
cargo build --locked --release --bin erallm
# Linux with NVIDIA CUDA instead:
# cargo build --locked --release -p erallm --features cuda
./target/release/erallm check \\
  --checkpoint format/vectors/minimal_checkpoint --json
./scripts/check.sh fast    # 0-GPU gate`;

const HF_DOWNLOAD = `hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw \\
  --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw`;

const HF_RUN_METAL = `erallm run Qwen4-35B-A3B-EraLLM-4.2bpw \\
  --backend metal --prompt "Hello"`;

/** Copied by the Release channels button: download, then run on macOS Metal. */
const HF_RUN = `${HF_DOWNLOAD}\n${HF_RUN_METAL}`;

const CHANNELS = `# HuggingFace checkpoints, live now (download locally first)
${HF_DOWNLOAD}
# macOS (Apple Silicon Metal):
${HF_RUN_METAL}
# Linux (NVIDIA CUDA):
# erallm run Qwen4-35B-A3B-EraLLM-4.2bpw \\
#   --backend cuda --prompt "Hello"
# crates.io, coming soon
cargo install --locked erallm
# PyPI, coming soon
uv pip install erallm-quant`;

const BIBTEX = `@software{erallm2026,
  title   = {EraLLM: Frontier Quantization and
             Multi-Platform Native Runtime},
  author  = {{EraLLM Contributors}},
  year    = {2026},
  url     = {${REPO}},
  license = {Apache-2.0}
}`;

function Code({ text }: { text: string }) {
  return (
    <pre>
      {text.split("\n").map((line, i) => (
        <span key={i}>
          {line.startsWith("#") ? <span className="c">{line}</span> : line}
          {"\n"}
        </span>
      ))}
    </pre>
  );
}

export default function Home() {
  return (
    <>
      <a className="skip" href="#results">Skip to results</a>
      <Header />
      <main className="wrap">
        <Hero />

        <section className="sec" id="results" aria-labelledby="h-results">
          <div className="sec__head"><h2 id="h-results">Footprint against fidelity</h2><span className="kicker">530k-token KL</span></div>
          <p className="sec__lead">Qwen4-35B-A3B, every checkpoint scored on the same tokens. Lower and further left is better.</p>
          <ParetoChart />
        </section>

        <section className="sec" id="hardware" aria-labelledby="h-hw">
          <div className="sec__head"><h2 id="h-hw">One checkpoint, two platforms</h2><span className="kicker">runtime</span></div>
          <p className="sec__lead">
            The same checkpoint directory loads on NVIDIA CUDA and Apple Metal. RTX 4090 numbers come from the final exports; Apple
            M4 Max numbers come from prior release checkpoints of the same size class.
          </p>
          <div className="hw">
            <Rtx4090 />
            <M4Max />
            <FitPicker />
          </div>
        </section>

        <section className="sec" id="install" aria-labelledby="h-install">
          <div className="sec__head"><h2 id="h-install">Build from source today</h2><span className="kicker">install</span></div>
          <p className="sec__lead">
            The format reader, conformance vectors and the native runtime (<code>erallm run</code>, <code>serve</code>,{" "}
            <code>bench</code>, <code>check</code> on CUDA and Metal) build from source today. The{" "}
            <a href={hfRepoUrl("4.2bpw")}>4.2bpw</a> and <a href={hfRepoUrl("3.3bpw")}>3.3bpw</a> checkpoints are live on
            HuggingFace. <code>erallm check</code> also verifies the bundled minimal checkpoint, with no GPU needed.
          </p>
          <div className="codes">
            <div className="panel">
              <div className="code__head">
                <span><b>Build from source</b><span className="code__state code__state--ok">available now</span></span>
                <CopyButton text={BUILD} name="build" />
              </div>
              <Code text={BUILD} />
            </div>
            <div className="panel">
              <div className="code__head">
                <span><b>Release channels</b><span className="code__state">checkpoints live, packages next</span></span>
                <CopyButton text={HF_RUN} name="channels" />
              </div>
              <Code text={CHANNELS} />
              <p className="fine hw__note">
                The 4.2bpw and 3.3bpw checkpoint repositories are live on <a href={HF_COLLECTION}>HuggingFace</a>. The crates.io and
                PyPI packages follow next.
              </p>
            </div>
          </div>
          <Layers />
        </section>

        <section className="sec" id="roadmap" aria-labelledby="h-road">
          <div className="sec__head"><h2 id="h-road">Next steps</h2><span className="kicker">roadmap</span></div>
          <p className="sec__lead">The format, both exports, the quantizer and the runtime cutover are done. v0.1.0 is live on GitHub and HuggingFace. crates.io and PyPI packages, EvalScope results and the M4 Max re-benchmark come next.</p>
          <NextSteps />
        </section>

        <section className="sec" id="faq" aria-labelledby="h-faq">
          <div className="sec__head"><h2 id="h-faq">How to read these numbers</h2><span className="kicker">methodology</span></div>
          <Faq />
        </section>

        <section className="sec" id="cite" aria-labelledby="h-cite">
          <div className="sec__head"><h2 id="h-cite">Citation</h2><span className="kicker">CITATION.cff</span></div>
          <div className="panel">
            <div className="code__head"><span><b>BibTeX</b></span><CopyButton text={BIBTEX} name="bibtex" /></div>
            <pre>{BIBTEX}</pre>
          </div>
          <p className="fine under">Cite the software release until a paper is available. Metadata lives in <a href={`${REPO}/blob/main/CITATION.cff`}>CITATION.cff</a>.</p>
        </section>
      </main>
      <Footer />
      <Analytics />
    </>
  );
}
