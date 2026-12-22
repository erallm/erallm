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

type State = "fits" | "tight" | "no" | "pending";

const rows = fitGroups.flatMap((g) => g.entries.map((e) => ({ ...e, base: g.base })));

function assess(peak: number, cap: number, margin: number): { state: State; free: number } {
  const free = cap - peak;
  return { state: free >= margin ? "fits" : free >= 0 ? "tight" : "no", free };
}

const STATE_TEXT: Record<State, string> = { fits: "Fits", tight: "Tight", no: "Does not fit", pending: "Not measured" };

interface Scored { rate: string; base: string; role?: string; kl: number; peak: number | null; state: State; free: number; detail: string }

/** Measured peak when present; otherwise a capacity verdict from the stated floor, with no invented peak. */
function score(r: (typeof rows)[number], platform: Platform, cap: number): Scored {
  const peak = platform === "gpu" ? r.gpuPeak4k : r.macRss;
  const base = { rate: r.rate, base: r.base, role: r.role, kl: r.kl };
  if (peak != null) return { ...base, peak, ...assess(peak, cap, MARGIN[platform]), detail: platform === "gpu" ? `${peak.toFixed(1)} of ${cap} GiB` : `~${peak.toFixed(1)} of ${cap} GiB (prior ref)` };
  if (platform === "gpu") {
    const floor = r.gpuFloor ?? Infinity;
    return cap < floor
      ? { ...base, peak: null, state: "no", free: -1, detail: cap <= 24 ? ">24 GiB VRAM, unsupported on 24 GB GPU" : `weights alone ${floor.toFixed(1)} GiB` }
      : { ...base, peak: null, state: "pending", free: 0, detail: "≥32 GB GPU, not benchmarked" };
  }
  const floor = r.macFloor ?? Infinity;
  return cap < floor
    ? { ...base, peak: null, state: "no", free: -1, detail: `needs ≥${floor} GB Apple Silicon` }
    : { ...base, peak: null, state: "pending", free: 0, detail: `≥${floor} GB Apple Silicon (pending)` };
}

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

  const scored = rows.map((r) => score(r, platform, cap));
  const measured = scored.filter((r): r is Scored & { peak: number } => r.peak != null);
  const fits = measured.filter((r) => r.state === "fits").sort((a, b) => a.kl - b.kl);
  const tight = measured.filter((r) => r.state === "tight").sort((a, b) => a.kl - b.kl);
  const pending = scored.filter((r) => r.state === "pending").sort((a, b) => a.kl - b.kl);
  const smallest = [...measured].sort((a, b) => a.peak - b.peak)[0];
  const roomy = fits.length === measured.length && measured.every((r) => r.free >= r.peak);
  const verdict = fits[0] ? (roomy ? "roomy" : "fits") : tight[0] ? "tight" : "none";
  const pickRate = fits[0]?.rate ?? "";

  // One event per settled choice, not per slider tick.
  useEffect(() => {
    const t = window.setTimeout(() => {
      void track("fit_checked", { platform, memory_gb: cap, verdict, pick: pickRate });
    }, 900);
    return () => window.clearTimeout(t);
  }, [platform, cap, verdict, pickRate]);

  const better = pending[0] && fits[0] && pending[0].kl < fits[0].kl ? pending[0] : undefined;
  // Mac peaks are historical M4 Max RSS of prior same-size-class checkpoints, so the copy stays an estimate.
  const gpu = platform === "gpu";
  const PENDING = "v2 Metal re-benchmark pending.";
  let rec;
  if (fits[0]) {
    const name = <strong>{ckptName(fits[0].rate, fits[0].base)}</strong>;
    const free = fits[0].free.toFixed(1);
    rec = (
      <>
        {gpu
          ? <>Pick {name}, the lowest Public KL with a measured fit, with {free} GiB to spare.</>
          : <>Pick {name}, the lowest Public KL among estimated fits, with an estimated ~{free} GiB headroom from prior same-size-class M4 Max RSS; {PENDING}</>}
        {better ? <> {better.rate} has lower KL but is not benchmarked on this platform yet.</> : null}
        {roomy && !better
          ? <> {gpu ? "Every measured checkpoint uses" : "Every prior same-size-class reference used"} under half of this memory. Larger base models are on the <a href={`${REPO}/blob/main/ROADMAP.md`}>roadmap</a>.</>
          : null}
      </>
    );
  } else if (tight[0]) {
    const name = <strong>{ckptName(tight[0].rate, tight[0].base)}</strong>;
    const free = tight[0].free.toFixed(1);
    rec = gpu
      ? <>Tight. {name} leaves only {free} GiB at its measured peak.</>
      : <>Tight. {name} has an estimated ~{free} GiB headroom from prior same-size-class M4 Max RSS; {PENDING}</>;
  } else {
    rec = gpu
      ? <>No checkpoint fits. The smallest, {smallest?.rate}, peaks at {smallest?.peak.toFixed(2)} GiB.</>
      : <>No checkpoint fits by prior same-size-class M4 Max RSS. The smallest reference, {smallest?.rate}, peaked at ~{smallest?.peak.toFixed(1)} GiB; {PENDING}</>;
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
            <span className="fit__name" title={`${r.base}-EraLLM-${r.rate}`}><b>{r.rate}</b><span>{r.role ?? `${r.base}-EraLLM`}</span></span>
            <svg viewBox="0 0 100 8" preserveAspectRatio="none" aria-hidden="true">
              {r.peak == null ? (
                <rect className="fit__slot" x="0.5" y="0.5" width="99" height="7" />
              ) : (
                <>
                  <rect className="fit__track" x="0" y="0" width="100" height="8" />
                  <rect className="fit__fill" x="0" y="0" width={Math.min(100, (r.peak / cap) * 100)} height="8" />
                </>
              )}
            </svg>
            <span className="fit__state">
              <b>{STATE_TEXT[r.state]}</b>
              <span>{r.detail}</span>
            </span>
          </li>
        ))}
      </ul>

      <p className="fit__rec" aria-live="polite">{rec}</p>
      {analyticsEnabled && verdict !== "fits" ? <Wish platform={platform} platformLabel={LABEL[platform]} memoryGb={cap} verdict={verdict} /> : null}
      <p className="fine fit__note">
        {platform === "gpu"
          ? "Bars show RTX 4090 total peak VRAM with a 4K prompt, erallm v0.2.0. Fits means at least 1 GiB left over; 5.1bpw peaks at 22.94 GiB (23,488 MiB), which leaves 1.05 GiB of the 24,564 MiB the RTX 4090 reports. 6.1bpw has no measured peak: its 25.86 GiB of non-PLE weights exceed 24 GiB."
          : "Bars show historical M4 Max peak RSS of prior checkpoints of the same size class; the v2 Metal re-benchmark is pending. Fits means at least 4 GiB left for macOS. 5.1bpw needs ≥48 GB and 6.1bpw ≥64 GB; neither is measured yet."}{" "}
        Other GPUs and Macs are untested.
      </p>
    </div>
  );
}
