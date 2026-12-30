import "../src/styles/site.css";
import { Footer, Header, Hero } from "../src/components/chrome";
import { Faq, Layers, M4Max, NextSteps, Rtx4090 } from "../src/components/sections";
import { CRATES_URL, HF_COLLECTION, PYPI_URL, RELEASE_URL, REPO, VERSION, hfRepoUrl } from "../src/data/metrics";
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

const INSTALL = `# macOS Apple Silicon (Metal) or 0-GPU check
cargo install --locked erallm
# Linux with NVIDIA CUDA instead:
# cargo install --locked erallm --features cuda
# Python: erallm-format and erallm-quant
uv pip install erallm
# Download a checkpoint, then run it on Metal
hf download erallm-dev/Qwen4-35B-A3B-EraLLM-4.2bpw \\
  --local-dir Qwen4-35B-A3B-EraLLM-4.2bpw
erallm run Qwen4-35B-A3B-EraLLM-4.2bpw \\
  --backend metal --prompt "Hello"
# Linux CUDA: use --backend cuda instead`;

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
          <div className="sec__head"><h2 id="h-results">Footprint against fidelity</h2><span className="kicker">full-vocab FP64 KL</span></div>
          <p className="sec__lead">Qwen4-35B-A3B: four EraLLM v2 exports and 17 matched baselines from four families (Unsloth Dynamic, ExLlamaV3, ISTA GSQ-RCO, GGUF), scored on the same tokens against the FP32-evaluated teacher. Lower and further left is better.</p>
          <ParetoChart />
        </section>

        <section className="sec" id="hardware" aria-labelledby="h-hw">
          <div className="sec__head"><h2 id="h-hw">One checkpoint, two platforms</h2><span className="kicker">runtime</span></div>
          <p className="sec__lead">
            The same checkpoint directory loads on NVIDIA CUDA (Linux and Windows x64) and Apple Metal. RTX 4090 numbers come from erallm {VERSION} on the
            3.3bpw, 4.2bpw and 5.1bpw exports. 4.2bpw is the speed and fidelity balance (213.2 tok/s decode, 18.18 GiB peak);
            5.1bpw is the highest-fidelity export on one 24 GiB card (147.3 tok/s, 21.50 GiB peak); 6.1bpw exceeds 24 GiB. Apple
            M4 Max numbers are historical, from prior release checkpoints of the same size class.
          </p>
          <div className="hw">
            <Rtx4090 />
            <M4Max />
            <FitPicker />
          </div>
        </section>

        <section className="sec" id="install" aria-labelledby="h-install">
          <div className="sec__head"><h2 id="h-install">Install {VERSION}</h2><span className="kicker">install</span></div>
          <p className="sec__lead">
            {VERSION} is published on <a href={CRATES_URL}>crates.io</a>, <a href={PYPI_URL}>PyPI</a> and{" "}
            <a href={RELEASE_URL}>GitHub Releases</a> (prebuilt macOS arm64 Metal, Linux <code>-nocuda</code>, and Windows x64 CUDA/<code>-nocuda</code> archives with{" "}
            <code>SHA256SUMS.txt</code>), alongside the verified <a href={HF_COLLECTION}>HuggingFace</a> checkpoints (
            <a href={hfRepoUrl("3.3bpw")}>3.3bpw</a>, <a href={hfRepoUrl("4.2bpw")}>4.2bpw</a>, <a href={hfRepoUrl("5.1bpw")}>5.1bpw</a>, <a href={hfRepoUrl("6.1bpw")}>6.1bpw</a>). Building from source also works,
            and <code>erallm check</code> verifies the bundled minimal checkpoint with no GPU needed.
          </p>
          <div className="codes">
            <div className="panel">
              <div className="code__head">
                <span><b>Install and run</b><span className="code__state code__state--ok">{VERSION} live</span></span>
                <CopyButton text={INSTALL} name="install" />
              </div>
              <Code text={INSTALL} />
              <p className="fine hw__note">
                Prebuilt binaries (macOS Metal, Linux <code>-nocuda</code>, Windows x64 CUDA/<code>-nocuda</code>) and <code>SHA256SUMS.txt</code> are on{" "}
                <a href={RELEASE_URL}>GitHub Releases</a>. Packages: <a href={CRATES_URL}>crates.io</a>,{" "}
                <a href={PYPI_URL}>PyPI</a> (<code>erallm-eval</code> is published separately). Checkpoints:{" "}
                <a href={HF_COLLECTION}>HuggingFace</a>. <code>erallm</code> also resolves <code>&lt;org&gt;/&lt;repo&gt;[:rev]</code> references from the local HF Hub cache or via <code>hf</code> on <code>PATH</code> (pass <code>--offline</code> for cache-only).
              </p>
            </div>
            <div className="panel">
              <div className="code__head">
                <span><b>Build from source</b><span className="code__state code__state--ok">available now</span></span>
                <CopyButton text={BUILD} name="build" />
              </div>
              <Code text={BUILD} />
            </div>
          </div>
          <Layers />
        </section>

        <section className="sec" id="roadmap" aria-labelledby="h-road">
          <div className="sec__head"><h2 id="h-road">Next steps</h2><span className="kicker">roadmap</span></div>
          <p className="sec__lead">The format, four exports, the quantizer and the runtime cutover are done. {VERSION} packages (crates.io, PyPI, GitHub Releases) and verified HuggingFace checkpoints are live. Paired 5-benchmark EvalScope 1.15.1 results (n=4,958) are published; full 16,551-item EvalScope and the v2 M4 Max re-benchmark come next.</p>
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
