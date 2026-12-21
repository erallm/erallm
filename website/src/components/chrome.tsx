import { BASE, CRATES_URL, EVALSCOPE, HEADLINE, MANIFESTS, METRICS_DATE, PAGE_DATE, PARAMS, PROTOCOL, PYPI_URL, RATES, RELEASE_URL, REPO, HF_COLLECTION, VERSION, SHOW_EVALSCOPE_PANEL, TOKENS, gib, points } from "../data/metrics";
import { Mark } from "./glyph";

export function Header() {
  return (
    <header className="top">
      <div className="wrap">
        <a className="brand" href="/">
          <Mark />
          <span className="brand__sep" aria-hidden="true" />
          EraLLM
        </a>
        <nav className="nav" aria-label="Primary">
          <a href="/#results">Results</a>
          <a href="/#hardware">Hardware</a>
          <a href="/#roadmap">Roadmap</a>
          <a href="/#install">Install</a>
          <a className="nav__gh" href={REPO}>GitHub</a>
        </nav>
      </div>
    </header>
  );
}

const baselines = points.filter((p) => p.kind === "baseline").length;
const exportsCount = points.filter((p) => p.kind === "export").length;

export function Hero() {
  const stats: [string, string][] = [
    ["params", `${(PARAMS / 1e9).toFixed(2)}B`],
    ["tokens", TOKENS.total],
    ["exports", String(exportsCount)],
    ["baselines", String(baselines)],
    ["metrics", METRICS_DATE],
  ];
  return (
    <section className="hero" id="hero" aria-labelledby="title">
      <div className="hero__head">
        <div>
          <h1 id="title" className="word"><Mark />EraLLM</h1>
          <p className="sub">Low-bit LLM quantization · native Rust runtime for CUDA and Metal</p>
        </div>
        <table className="stats" aria-label="Evidence at a glance">
          <tbody>
            {stats.map(([k, v]) => (
              <tr key={k}><td>{k}</td><td>{v}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="lede">
        <p>
          <strong>{BASE}</strong> in {gib(HEADLINE.disk)}&nbsp;GiB. One checkpoint for RTX&nbsp;4090 and Apple&nbsp;Silicon.
        </p>
        <div className="ctas">
          <a className="btn btn--ink" href="#install">Install {VERSION} →</a>
          <a className="btn" href={REPO}>View on GitHub</a>
        </div>
      </div>
      <p className="prerel">
        {VERSION} is live on <a href={RELEASE_URL}>GitHub Releases</a>, <a href={CRATES_URL}>crates.io</a>,{" "}
        <a href={PYPI_URL}>PyPI</a> and <a href={HF_COLLECTION}>HuggingFace</a> (verified erallm-dev).{" "}
        <a href="#roadmap">See the roadmap ↓</a>
      </p>
    </section>
  );
}

export function Footer() {
  return (
    <footer className="foot">
      <div className="wrap">
        <div className="foot__row">
          <span><b>EraLLM</b> · Apache-2.0 · page updated {PAGE_DATE}</span>
          <span className="foot__links">
            <a href={REPO}>GitHub</a>
            <a href={HF_COLLECTION}>HuggingFace</a>
            <a href={`${REPO}/blob/main/CONTRIBUTING.md`}>Contributing</a>
            <a href={`${REPO}/blob/main/SECURITY.md`}>Security</a>
            <a href={`${REPO}/blob/main/THIRD_PARTY_NOTICES.md`}>Third-party notices</a>
            <a href="/llms.txt">llms.txt</a>
          </span>
        </div>
        <p className="foot__prov">
          evidence: manifests {RATES.map((r) => `${r} ${MANIFESTS[r]}`).join(", ")} · {PROTOCOL.label} · Public {TOKENS.total} + Chat {PROTOCOL.chatItems}i{SHOW_EVALSCOPE_PANEL ? ` · EvalScope ${EVALSCOPE.version} (BF16 reference)` : null}
        </p>
        <p className="fine foot__legal">
          EraLLM is an independent open-source project. It is not affiliated with or endorsed by Alibaba Cloud (Qwen), NVIDIA, Apple,
          Unsloth, the ExLlamaV3, llama.cpp, ggml or mlx projects, or ModelScope (EvalScope). NVIDIA, GeForce and RTX are trademarks of
          NVIDIA Corporation. Apple and Metal are trademarks of Apple Inc. Other names are trademarks of their respective owners.
        </p>
      </div>
    </footer>
  );
}
