import { useEffect, useState } from "react";
import { comparisons, familyLabel, points, TOKENS, METRICS_DATE, type Family, type Point } from "../data/metrics";
import { track } from "../lib/analytics";
import { Glyph, markerPath } from "../components/glyph";

type Axis = "disk" | "gpu";
// plate: draw a backing plate where a series line has to pass behind the label.
type Label = [dx: number, dy: number, anchor: "start" | "middle" | "end", plate?: boolean];

// Hand-placed label offsets per view, checked against screenshots at 1440 and 390 px.
const LABELS: Record<Axis | "narrow", Partial<Record<string, Label>>> = {
  disk: { e33: [0, -12, "middle"], e37: [-14, 9, "end"], e42: [-12, 20, "end"], e455: [12, 4, "start"],
    udq2: [8, -8, "start"], udq3: [9, -6, "start"], udq4: [-10, -8, "end", true], udq5: [-8, 20, "end"],
    x417: [9, -8, "start"], x608: [8, -8, "start"], q4km: [9, 4, "start"], ista: [-10, -8, "end"] },
  gpu: { e33: [0, -30, "middle"], e37: [-12, 4, "end"], e42: [-12, 20, "end"], e455: [10, 22, "start"],
    udq2: [8, -8, "start"], udq3: [9, -6, "start"], udq4: [10, -8, "start"], udq5: [0, 20, "middle"],
    x417: [9, 16, "start"], q4km: [-9, 4, "end"], ista: [10, 4, "start"] },
  narrow: { e33: [0, -14, "middle"], e42: [-14, 4, "end"], udq2: [8, -6, "start"], udq4: [8, 4, "start"], q4km: [8, 4, "start"], x417: [8, -6, "start"] },
};

const labelText = (p: Point, narrow: boolean) => (narrow || p.kind !== "export" ? p.short : `EraLLM ${p.short}`);

const byId = Object.fromEntries(points.map((p) => [p.id, p])) as Record<string, Point>;
const gib = (v: number | null) => (v == null ? "n/a" : `${v.toFixed(2)} GiB`);

/** Measured Pareto frontier: points no other point beats on both axes (smaller and lower KL). */
function frontier(pts: Point[], val: (p: Point) => number): Point[] {
  const out: Point[] = [];
  let best = Infinity;
  for (const p of [...pts].sort((a, b) => val(a) - val(b))) if (p.kl < best) { out.push(p); best = p.kl; }
  return out;
}

/** Monotone cubic (Fritsch-Carlson) through pixel points sorted by x: smooth, no overshoot. */
function smooth(xy: [number, number][]): string {
  const f = (v: number) => v.toFixed(1);
  const n = xy.length;
  const P = (i: number) => xy[i]!;
  if (n < 3) return xy.map(([x, y], i) => `${i ? "L" : "M"}${f(x)},${f(y)}`).join("");
  const d = xy.slice(1).map(([x, y], i) => (y - P(i)[1]) / (x - P(i)[0]));
  const D = (i: number) => d[i]!;
  const m = xy.map((_, i) => (i === 0 ? D(0) : i === n - 1 ? D(n - 2) : D(i - 1) * D(i) <= 0 ? 0 : (D(i - 1) + D(i)) / 2));
  for (let i = 0; i < n - 1; i++) {
    if (D(i) === 0) { m[i] = 0; m[i + 1] = 0; continue; }
    const a = m[i]! / D(i), b = m[i + 1]! / D(i), q = a * a + b * b;
    if (q > 9) { const t = 3 / Math.sqrt(q); m[i] = t * a * D(i); m[i + 1] = t * b * D(i); }
  }
  let out = `M${f(P(0)[0])},${f(P(0)[1])}`;
  for (let i = 0; i < n - 1; i++) {
    const [x0, y0] = P(i), [x1, y1] = P(i + 1), h = (x1 - x0) / 3;
    out += `C${f(x0 + h)},${f(y0 + m[i]! * h)} ${f(x1 - h)},${f(y1 - m[i + 1]! * h)} ${f(x1)},${f(y1)}`;
  }
  return out;
}

// Replaces the "GiB · KL" sub-label where the point needs context in that view.
const SUBNOTE: Partial<Record<Axis, Partial<Record<string, string>>>> = {
  gpu: { udq4: "OOM at full GPU offload", udq5: "needs CPU offload" },
};

interface PlotArgs { axis: Axis; narrow: boolean; sel: string | null; onHover: (id: string | null) => void; onPick: (id: string) => void }

function Plot({ axis, narrow, sel, onHover, onPick }: PlotArgs) {
  const W = narrow ? 360 : 640;
  const H = narrow ? 380 : 480;
  const m = { t: 14, r: narrow ? 12 : 20, b: 44, l: narrow ? 44 : 56 };
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  const xd: [number, number] = axis === "disk" ? [18, 56] : [12, 28];
  const xstep = axis === "disk" ? (narrow ? 10 : 5) : narrow ? 4 : 2;
  const yd = [Math.log(0.032), Math.log(0.175)] as const;
  const X = (v: number) => m.l + ((v - xd[0]) / (xd[1] - xd[0])) * iw;
  const Y = (v: number) => m.t + ih - ((Math.log(v) - yd[0]) / (yd[1] - yd[0])) * ih;
  const yt = narrow ? [0.04, 0.06, 0.08, 0.12, 0.16] : [0.04, 0.05, 0.06, 0.08, 0.1, 0.12, 0.16];
  const xt: number[] = [];
  for (let v = Math.ceil(xd[0] / xstep) * xstep; v <= xd[1]; v += xstep) xt.push(v);
  const pts = points.filter((p) => p[axis] != null);
  const val = (p: Point) => p[axis] as number;
  const series = (["ud", "exl3", "era"] as Family[]).map((f) => pts.filter((p) => p.family === f).sort((a, b) => val(a) - val(b)));
  const order = [...pts].sort((a, b) => Number(a.family === "era") - Number(b.family === "era"));
  const labels = narrow ? LABELS.narrow : LABELS[axis];
  const front = frontier(pts, val).map((p) => [X(val(p)), Y(p.kl)] as [number, number]);
  const right = m.l + iw;
  const f0 = front[0]!, fk = front[front.length - 1]!;
  const dominated = [[f0[0], m.t], ...front, [right, fk[1]], [right, m.t]].map(([x, y]) => `${x!.toFixed(1)},${y!.toFixed(1)}`).join(" ");

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className={narrow ? "chart__narrow" : "chart__wide"}
      // oxlint-disable-next-line jsx-a11y/prefer-tag-over-role -- SVG cannot contain <fieldset>; role="group" names the focusable points.
      role="group"
      aria-label={`Mean KL divergence against ${axis === "disk" ? "disk footprint" : "weights without the PLE table"}, log scale. Tab moves between points.`}>
      <g className="ax">
        <polygon className="dom" points={dominated} />
        {axis === "gpu" && (
          <>
            <rect className="wall" x={X(24)} y={m.t} width={X(28) - X(24)} height={ih} />
            <line className="wall-line" x1={X(24)} x2={X(24)} y1={m.t} y2={m.t + ih} />
            <text className="wall-label" x={X(24) - 6} y={m.t + 14} textAnchor="end">24 GiB RTX 4090</text>
          </>
        )}
        {yt.map((v) => (
          <g key={v}>
            <line className="gridl" x1={m.l} x2={m.l + iw} y1={Y(v)} y2={Y(v)} />
            <text className="tick" x={m.l - 8} y={Y(v) + 4} textAnchor="end">{v.toFixed(2)}</text>
          </g>
        ))}
        {xt.map((v) => (
          <g key={v}>
            <line className="gridl" x1={X(v)} x2={X(v)} y1={m.t} y2={m.t + ih} />
            <text className="tick" x={X(v)} y={m.t + ih + 18} textAnchor="middle">{v}</text>
          </g>
        ))}
        <line x1={m.l} x2={m.l + iw} y1={m.t + ih} y2={m.t + ih} />
        <text className="ax-title" x={m.l + iw / 2} y={H - 6} textAnchor="middle">
          {axis === "disk" ? "Disk footprint, GiB (all runnable weights)" : "Weights without the PLE table (non-PLE shards), GiB"}
        </text>
        <text className="ax-title" textAnchor="middle" transform={`translate(${narrow ? 8 : 12},${m.t + ih / 2}) rotate(-90)`}>
          {narrow ? "Mean KL vs BF16 (log)" : "Mean KL vs BF16 · log · lower is better"}
        </text>
      </g>
      {!narrow && axis === "disk" && (
        <g className="dom-label">
          <text x={right - 8} y={Y(0.104)} textAnchor="end">Dominated region</text>
          <text className="dom-label__sub" x={right - 8} y={Y(0.104) + 14} textAnchor="end">larger and less faithful</text>
        </g>
      )}
      <path className="front" d={front.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("")} />
      {series.map((s) => s.length > 1 && s[0] && (
        <path key={s[0].family} className={`ser ser--${s[0].family}`} d={smooth(s.map((p) => [X(val(p)), Y(p.kl)]))} />
      ))}
      {order.map((p) => {
        const cx = X(val(p));
        const cy = Y(p.kl);
        const L = labels[p.id];
        // Sweep points carry only their name; their values are on the hover card.
        const sub = narrow || p.kind === "sweep" ? null : (SUBNOTE[axis]?.[p.id] ?? `${val(p).toFixed(2)} GiB · ${p.kl.toFixed(4)}`);
        const ly = L ? cy + L[1] - (sub && L[1] < 0 ? 13 : 0) : 0;
        const pick = () => onPick(p.id);
        return (
          <g key={p.id}>
            <g className={`pt pt--${p.family}${p.kind === "sweep" ? " pt--sweep" : ""}${p.id === sel ? " is-sel" : ""}`}
              transform={`translate(${cx.toFixed(1)},${cy.toFixed(1)})`} tabIndex={0}
              // oxlint-disable-next-line jsx-a11y/prefer-tag-over-role -- SVG cannot contain <button>; this <g> handles Enter and Space itself.
              role="button"
              aria-label={`${p.name}: ${gib(val(p))}, mean KL ${p.kl.toFixed(4)}`} aria-pressed={p.id === sel}
              onPointerEnter={() => onHover(p.id)} onPointerLeave={() => onHover(null)}
              onFocus={() => onHover(p.id)} onBlur={() => onHover(null)} onClick={pick}
              onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } }}>
              <circle className="hit" r={16} />
              <circle className="ring" r={14} />
              <path className="mk" d={markerPath[p.family]} />
            </g>
            {L && (
              <>
                {L[3] && (() => {
                  // Width estimate: 7 px per label glyph (11.5 px semibold), 6.3 px per mono glyph (10.5 px).
                  const w = Math.max(labelText(p, narrow).length * 7, (sub?.length ?? 0) * 6.3) + 8;
                  const x0 = L[2] === "end" ? cx + L[0] - w + 4 : L[2] === "middle" ? cx + L[0] - w / 2 : cx + L[0] - 4;
                  return <rect className="lbl-plate" x={x0} y={ly - 12} width={w} height={sub ? 29 : 16} rx="2" />;
                })()}
                <text className={`lbl lbl--${p.family}`} x={cx + L[0]} y={ly} textAnchor={L[2]}>
                  {labelText(p, narrow)}
                </text>
                {sub && (
                  <text className={`lbl-sub${SUBNOTE[axis]?.[p.id] ? " lbl-sub--warn" : ""}`} x={cx + L[0]} y={ly + 13} textAnchor={L[2]}>{sub}</text>
                )}
              </>
            )}
          </g>
        );
      })}
    </svg>
  );
}

const kindLabel: Record<Point["kind"], string> = { export: "exported checkpoint", sweep: "sweep, not exported", baseline: "baseline" };
const minus = (v: number) => v.toFixed(2).replace("-", "−");

function MethodCard() {
  return (
    <>
      <span className="kicker">How points are scored</span>
      <h3>Same tokens, same rule</h3>
      <dl className="pcard__list">
        <div><dt>Tokens</dt><dd>{TOKENS.total} · {TOKENS.sequences.toLocaleString("en-US")} × {TOKENS.length}</dd></div>
        <div><dt>Splits</dt><dd>WikiText-2, FLORES 7-lang, FLORES zh</dd></div>
        <div><dt>Mean KL</dt><dd>vs BF16, over its top 256 tokens</dd></div>
        <div><dt>Top-1</dt><dd>argmax agreement with BF16</dd></div>
        <div><dt>Disk</dt><dd>all runnable weights, PLE included</dd></div>
        <div><dt>Non-PLE</dt><dd>weights without the PLE table (non-PLE shards)</dd></div>
      </dl>
      <p className="pcard__hint">Hover a point to preview it; click or tap to pin it.</p>
    </>
  );
}

function PointCard({ p, pinned, onClear }: { p: Point; pinned: boolean; onClear: () => void }) {
  const c = comparisons[p.id];
  const vs = c ? byId[c.versus] : undefined;
  return (
    <>
      <div className="pcard__top">
        <span className="kicker">{familyLabel[p.family]} · {kindLabel[p.kind]}</span>
        {pinned && <button type="button" className="pcard__x" onClick={onClear} aria-label="Unpin and show the scoring method">×</button>}
      </div>
      <h3>{p.name}</h3>
      <dl className="pcard__nums">
        <div><dt>Disk</dt><dd>{gib(p.disk)}</dd></div>
        <div><dt>Non-PLE</dt><dd>{gib(p.gpu)}</dd></div>
        <div><dt>Mean KL</dt><dd>{p.kl.toFixed(6)}</dd></div>
        <div><dt>Top-1</dt><dd>{p.top1.toFixed(2)}%</dd></div>
      </dl>
      {c && vs && (
        <div className="pcard__vs">
          <span>vs {vs.name}</span>
          <b>{minus(c.klDeltaPct)}% mean KL</b>
          <b>{c.diskSavedGib.toFixed(2)} GiB smaller</b>
          {c.ci95 && <span>95% CI {minus(c.ci95[0])}% to {minus(c.ci95[1])}%</span>}
        </div>
      )}
      {c?.detail && <p className="pcard__fine">{c.detail}</p>}
      {p.note && <p className="pcard__fine mono">{p.note}</p>}
    </>
  );
}

export default function ParetoChart() {
  const [axis, setAxis] = useState<Axis>("disk");
  const [pin, setPin] = useState<string | null>(null);
  // Escape unpins the selected point. Listen on the window only while a point is pinned.
  useEffect(() => {
    if (!pin) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setPin(null); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [pin]);
  const [hover, setHover] = useState<string | null>(null);
  const shown = hover ?? pin;
  const p = shown ? byId[shown] : undefined;
  const onPick = (id: string) => {
    const next = pin === id ? null : id;
    setPin(next);
    if (next) void track("pareto_point_pinned", { point: next, axis });
  };
  const changeAxis = (a: Axis) => {
    setAxis(a);
    void track("pareto_axis_changed", { axis: a });
  };
  const plot = { axis, sel: pin, onHover: setHover, onPick };

  return (
    <div>
      <div className="bar">
        <fieldset className="seg" aria-label="Horizontal axis">
          <button type="button" aria-pressed={axis === "disk"} onClick={() => changeAxis("disk")}>Disk footprint</button>
          <button type="button" aria-pressed={axis === "gpu"} onClick={() => changeAxis("gpu")}>Without PLE</button>
        </fieldset>
        <span className="bar__meta">{TOKENS.total} tokens · {TOKENS.sequences.toLocaleString("en-US")} × {TOKENS.length} · metrics {METRICS_DATE}</span>
      </div>
      <div className="pareto">
        <div className="panel chart">
          <p className="chart__title">Mean KL divergence vs BF16</p>
          <div className="legend" aria-hidden="true">
            <span><Glyph family="era" />EraLLM export</span>
            <span><Glyph family="era" hollow />EraLLM sweep</span>
            <span><Glyph family="ud" />Unsloth UD</span>
            <span><Glyph family="exl3" />ExLlamaV3</span>
            <span><Glyph family="ggml" />ggml</span>
            <span><Glyph family="ista" />ISTA</span>
            <span><svg viewBox="0 0 18 12" className="legend__line"><path className="front" d="M0 6H18" /></svg>Measured Pareto frontier</span>
          </div>
          <Plot {...plot} narrow={false} />
          <Plot {...plot} narrow />
        </div>
        <aside className={`panel pcard${p ? " is-point" : ""}`} aria-live="polite">
          {p ? <PointCard p={p} pinned={!hover && pin === p.id} onClear={() => setPin(null)} /> : <MethodCard />}
        </aside>
      </div>
    </div>
  );
}
