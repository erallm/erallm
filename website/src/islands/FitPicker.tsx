import { useEffect, useId, useState } from "react";
import { REPO, ckptName, fitGroups } from "../data/metrics";
import { analyticsEnabled, track } from "../lib/analytics";
import Wish from "../components/Wish";

type Platform = "gpu" | "mac";

// Memory sizes people actually buy. GPU: consumer and workstation cards. Mac: unified-memory configurations.
const STOPS: Record<Platform, number[]> = {
  gpu: [8, 12, 16, 20, 24, 32, 48, 80, 96],
  mac: [16, 18, 24, 32, 36, 48, 64, 96, 128, 192],
};
const DEFAULT: Record<Platform, number> = { gpu: 24, mac: 32 };
// Fits = measured peak plus this margin. GPU: allocator slack. Mac: memory left for macOS and apps.
const MARGIN: Record<Platform, number> = { gpu: 1, mac: 4 };
const LABEL: Record<Platform, string> = { gpu: "NVIDIA GPU", mac: "Apple Silicon" };
const MEM: Record<Platform, string> = { gpu: "GPU memory", mac: "Unified memory" };

type State = "fits" | "tight" | "no";

const rows = fitGroups.flatMap((g) => g.entries.map((e) => ({ ...e, base: g.base })));

function assess(peak: number, cap: number, margin: number): { state: State; free: number } {
  const free = cap - peak;
  return { state: free >= margin ? "fits" : free >= 0 ? "tight" : "no", free };
}

const STATE_TEXT: Record<State, string> = { fits: "Fits", tight: "Tight", no: "Does not fit" };

export default function FitPicker() {
  const id = useId();
  const [platform, setPlatform] = useState<Platform>("gpu");
  const [cap, setCap] = useState(DEFAULT.gpu);
  const stops = STOPS[platform];
  const idx = Math.max(0, stops.indexOf(cap));

  const pick = (p: Platform) => {
    setPlatform(p);
    setCap(DEFAULT[p]);
  };

  const scored = rows.map((r) => {
    const peak = platform === "gpu" ? r.gpuPeak4k : r.macRss;
    return { ...r, peak, ...assess(peak, cap, MARGIN[platform]) };
  });
  const fits = scored.filter((r) => r.state === "fits").sort((a, b) => a.kl - b.kl);
  const tight = scored.filter((r) => r.state === "tight").sort((a, b) => a.kl - b.kl);
  const smallest = [...scored].sort((a, b) => a.peak - b.peak)[0];
  const roomy = fits.length === scored.length && scored.every((r) => r.free >= r.peak);
  const verdict = fits[0] ? (roomy ? "roomy" : "fits") : tight[0] ? "tight" : "none";
  const pickRate = fits[0]?.rate ?? "";

  // One event per settled choice, not per slider tick.
  useEffect(() => {
    const t = window.setTimeout(() => {
      void track("fit_checked", { platform, memory_gb: cap, verdict, pick: pickRate });
    }, 900);
    return () => window.clearTimeout(t);
  }, [platform, cap, verdict, pickRate]);

  let rec;
  if (fits[0]) {
    rec = (
      <>
        Pick <strong>{ckptName(fits[0].rate, fits[0].base)}</strong>, the lowest mean KL that fits, with {fits[0].free.toFixed(1)} GiB to spare.
        {roomy ? <> Every published checkpoint uses under half of this memory. Larger base models are on the <a href={`${REPO}/blob/main/ROADMAP.md`}>roadmap</a>.</> : null}
      </>
    );
  } else if (tight[0]) {
    rec = <>Tight. <strong>{ckptName(tight[0].rate, tight[0].base)}</strong> leaves only {tight[0].free.toFixed(1)} GiB at its measured peak.</>;
  } else {
    rec = <>Neither checkpoint fits. The smallest, {smallest?.rate}, peaks at {smallest?.peak.toFixed(2)} GiB.</>;
  }

  return (
    <div className="panel fit">
      <div className="hw__head">
        <h3>Which checkpoint fits my machine?</h3>
        <fieldset className="seg" aria-label="Platform">
          {(Object.keys(LABEL) as Platform[]).map((p) => (
            <button key={p} type="button" aria-pressed={platform === p} onClick={() => pick(p)}>{LABEL[p]}</button>
          ))}
        </fieldset>
      </div>

      <div className="fit__mem">
        <div className="fit__memhead">
          <label htmlFor={id}>{MEM[platform]}</label>
          <output htmlFor={id}>{cap} GB</output>
        </div>
        <input
          id={id}
          type="range"
          min={0}
          max={stops.length - 1}
          step={1}
          value={idx}
          aria-valuetext={`${cap} GB`}
          onChange={(e) => setCap(stops[Number(e.target.value)] ?? cap)}
        />
        <div className="fit__ticks" aria-hidden="true">
          {stops.map((s) => <span key={s} className={s === cap ? "is-on" : undefined}>{s}</span>)}
        </div>
      </div>

      <ul className="fit__rows">
        {scored.map((r) => (
          <li key={r.base + r.rate} className={`fit__row is-${r.state}`}>
            <span className="fit__name"><b>{r.rate}</b><span>{r.base}-EraLLM</span></span>
            <svg viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true">
              <rect className="fit__track" x="0" y="0" width="100" height="8" />
              <rect className="fit__fill" x="0" y="0" width={Math.min(100, (r.peak / cap) * 100)} height="8" />
            </svg>
            <span className="fit__state">
              <b>{STATE_TEXT[r.state]}</b>
              <span>{r.peak.toFixed(1)} of {cap} GiB</span>
            </span>
          </li>
        ))}
      </ul>

      <p className="fit__rec" aria-live="polite">{rec}</p>
      {analyticsEnabled && verdict !== "fits" ? <Wish platform={platform} platformLabel={LABEL[platform]} memoryGb={cap} verdict={verdict} /> : null}
      <p className="fine fit__note">
        {platform === "gpu"
          ? "Bars show RTX 4090 peak VRAM with a 4K prompt. Fits means at least 1 GiB left over."
          : "Bars show M4 Max peak RSS of prior release checkpoints of the same size class. Fits means at least 4 GiB left for macOS."}{" "}
        Other GPUs and Macs are untested.
      </p>
    </div>
  );
}
