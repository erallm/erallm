import { useEffect, useState } from "react";
import { comparisons, familyLabel, points, METRICS_DATE, PROTOCOL, TOKENS, type Family, type Metric, type Point } from "../data/metrics";
import { track } from "../lib/analytics";
import { Glyph, markerPath } from "../components/glyph";

type Label = [dx: number, dy: number, anchor: "start" | "middle" | "end"];

const METRIC_TEXT: Record<Metric, { tab: string; axis: string; short: string }> = {
  kl: { tab: "Public 530k", axis: "Public 530k KL", short: "Public KL" },
  chatKl: { tab: "Chat 152i", axis: "Chat 152i macro KL", short: "Chat KL" },
};

// Hand-placed label offsets per metric and width, checked against screenshots at 1440 and 390 px.
const LABELS: Record<Metric, Record<"wide" | "narrow", Partial<Record<string, Label>>>> = {
  kl: {
    wide: { e33: [12, -6, "start"], e42: [-12, 18, "end"], e61: [-12, 4, "end"], q4km: [10, 4, "start"], udq4: [-6, -14, "middle"],
      x417: [10, -6, "start"], x608: [0, 24, "middle"], q8_0: [0, -16, "middle"] },
    narrow: { e33: [10, 4, "start"], e42: [-10, 4, "end"], e61: [-10, 4, "end"], q4km: [-9, 4, "end"], udq4: [9, 4, "start"],
      x417: [9, -4, "start"], x608: [6, 18, "start"], q8_0: [0, -11, "middle"] },
  },
  chatKl: {
    wide: { e33: [12, 4, "start"], e42: [-12, 4, "end"], e61: [10, 18, "start"], q4km: [10, 4, "start"], udq4: [12, -4, "start"],
      x417: [10, -6, "start"], x608: [0, -16, "middle"], q8_0: [0, -16, "middle"] },
    narrow: { e33: [10, 4, "start"], e42: [-10, 4, "end"], e61: [8, 14, "start"], q4km: [-9, 4, "end"], udq4: [8, 12, "start"],
      x417: [9, -4, "start"], x608: [0, -11, "middle"], q8_0: [0, -11, "middle"] },
  },
};

const labelText = (p: Point, narrow: boolean) => (narrow || p.kind !== "export" ? p.short : `EraLLM ${p.short}`);

const byId = Object.fromEntries(points.map((p) => [p.id, p])) as Record<string, Point>;
const gib = (v: number | null) => (v == null ? "n/a" : `${v.toFixed(2)} GiB`);
const signed = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v).toFixed(1)}%`;

/** Measured Pareto frontier: points no other point beats on both axes (smaller and lower KL). */
function frontier(pts: Point[], metric: Metric): Point[] {
  const out: Point[] = [];
  let best = Infinity;
  for (const p of [...pts].sort((a, b) => a.disk - b.disk)) if (p[metric] < best) { out.push(p); best = p[metric]; }
  return out;
}

interface PlotArgs { metric: Metric; narrow: boolean; sel: string | null; onHover: (id: string | null) => void; onPick: (id: string) => void }

function Plot({ metric, narrow, sel, onHover, onPick }: PlotArgs) {
  const W = narrow ? 360 : 640;
  const H = narrow ? 380 : 480;
  const m = { t: 14, r: narrow ? 14 : 20, b: 44, l: narrow ? 44 : 56 };
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  // Shared axes for both metrics, so toggling moves points rather than rescaling the frame.
  const xd: [number, number] = [18, 60];
  const xstep = narrow ? 10 : 5;
  const yd = [Math.log(0.015), Math.log(0.11)] as const;
  const X = (v: number) => m.l + ((v - xd[0]) / (xd[1] - xd[0])) * iw;
  const Y = (v: number) => m.t + ih - ((Math.log(v) - yd[0]) / (yd[1] - yd[0])) * ih;
  const yt = narrow ? [0.02, 0.03, 0.05, 0.08] : [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1];
  const xt: number[] = [];
  for (let v = Math.ceil(xd[0] / xstep) * xstep; v <= xd[1]; v += xstep) xt.push(v);
  const series = (["exl3", "era"] as Family[]).map((f) => points.filter((p) => p.family === f).sort((a, b) => a.disk - b.disk));
  const order = [...points].sort((a, b) => Number(a.family === "era") - Number(b.family === "era"));
  const labels = LABELS[metric][narrow ? "narrow" : "wide"];
  const front = frontier(points, metric).map((p) => [X(p.disk), Y(p[metric])] as [number, number]);
  const right = m.l + iw;
  const f0 = front[0]!, fk = front[front.length - 1]!;
  const dominated = [[f0[0], m.t], ...front, [right, fk[1]], [right, m.t]].map(([x, y]) => `${x!.toFixed(1)},${y!.toFixed(1)}`).join(" ");
  const frontPath = front.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className={narrow ? "chart__narrow" : "chart__wide"}
      // oxlint-disable-next-line jsx-a11y/prefer-tag-over-role -- SVG cannot contain <fieldset>; role="group" names the focusable points.
      role="group"
      aria-label={`${METRIC_TEXT[metric].axis} against disk footprint, log scale. Tab moves between points.`}>
      <g className="ax">
        <polygon className="dom" points={dominated} />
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
        <text className="ax-title" x={m.l + iw / 2} y={H - 6} textAnchor="middle">Disk footprint, GiB (all runnable weights)</text>
        <text className="ax-title" textAnchor="middle" transform={`translate(${narrow ? 8 : 12},${m.t + ih / 2}) rotate(-90)`}>
          {narrow ? `${METRIC_TEXT[metric].short} (log)` : `${METRIC_TEXT[metric].axis} · log · lower is better`}
        </text>
      </g>
      {!narrow && (
        <g className="dom-label">
          <text x={right - 8} y={m.t + 20} textAnchor="end">Dominated region</text>
          <text className="dom-label__sub" x={right - 8} y={m.t + 34} textAnchor="end">larger and less faithful</text>
        </g>
      )}
      <path className="front" d={frontPath} />
      {series.map((s) => s.length > 1 && s[0] && (
        <path key={s[0].family} className={`ser ser--${s[0].family}`}
          d={s.map((p, i) => `${i ? "L" : "M"}${X(p.disk).toFixed(1)},${Y(p[metric]).toFixed(1)}`).join("")} />
      ))}
      {order.map((p) => {
        const cx = X(p.disk);
        const cy = Y(p[metric]);
        const L = labels[p.id];
        const sub = narrow ? null : `${p.disk.toFixed(2)} GiB · ${p[metric].toFixed(4)}`;
        const ly = L ? cy + L[1] - (sub && L[1] < 0 ? 13 : 0) : 0;
        const pick = () => onPick(p.id);
        return (
          <g key={p.id}>
            <g className={`pt pt--${p.family}${p.id === sel ? " is-sel" : ""}`}
              transform={`translate(${cx.toFixed(1)},${cy.toFixed(1)})`} tabIndex={0}
              // oxlint-disable-next-line jsx-a11y/prefer-tag-over-role -- SVG cannot contain <button>; this <g> handles Enter and Space itself.
              role="button"
              aria-label={`${p.name}: ${gib(p.disk)}, ${METRIC_TEXT[metric].axis} ${p[metric].toFixed(6)}`} aria-pressed={p.id === sel}
              onPointerEnter={() => onHover(p.id)} onPointerLeave={() => onHover(null)}
              onFocus={() => onHover(p.id)} onBlur={() => onHover(null)} onClick={pick}
              onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } }}>
              <circle className="hit" r={16} />
              <circle className="ring" r={14} />
              <path className="mk" d={markerPath[p.family]} />
            </g>
            {L && (
              <>
                <text className={`lbl lbl--${p.family}`} x={cx + L[0]} y={ly} textAnchor={L[2]}>{labelText(p, narrow)}</text>
                {sub && <text className="lbl-sub" x={cx + L[0]} y={ly + 13} textAnchor={L[2]}>{sub}</text>}
              </>
            )}
          </g>
        );
      })}
    </svg>
  );
}

const kindLabel: Record<Point["kind"], string> = { export: "exported checkpoint", baseline: "matched baseline" };

function MethodCard() {
  return (
    <>
      <span className="kicker">How points are scored</span>
      <h3>Same teacher, same rule</h3>
      <dl className="pcard__list">
        <div><dt>KL</dt><dd>full vocabulary, FP64 reduction</dd></div>
        <div><dt>Teacher</dt><dd>{PROTOCOL.reference}: BF16 weights run in FP32, TF32 off, {PROTOCOL.routing} routing</dd></div>
        <div><dt>Public 530k</dt><dd>{PROTOCOL.publicTokens} tokens · {TOKENS.sequences.toLocaleString("en-US")} × {TOKENS.length}, token mean</dd></div>
        <div><dt>Chat 152i</dt><dd>{PROTOCOL.chatItems} items, {PROTOCOL.chatTokens} response tokens, macro over {PROTOCOL.chatStrata}</dd></div>
        <div><dt>Disk</dt><dd>all runnable weights, PLE included</dd></div>
      </dl>
      <p className="pcard__hint">Hover a point to preview it; click or tap to pin it.</p>
    </>
  );
}

function PointCard({ p, pinned, onClear }: { p: Point; pinned: boolean; onClear: () => void }) {
  const c = comparisons[p.id];
  const vs = c ? byId[c.versus] : undefined;
  const vs2 = c?.secondary ? byId[c.secondary.versus] : undefined;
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
        <div><dt>Public KL</dt><dd>{p.kl.toFixed(6)}</dd></div>
        <div><dt>Chat KL</dt><dd>{p.chatKl.toFixed(6)}</dd></div>
      </dl>
      {c && vs && (
        <div className="pcard__vs">
          <span>vs {vs.name}, {c.diskSavedGib.toFixed(2)} GiB smaller</span>
          <b>{signed(c.klDeltaPct)} Public KL</b>
          <b className={c.chatDeltaPct > 0 && !c.chatTie ? "is-worse" : undefined}>{signed(c.chatDeltaPct)} Chat KL{c.chatTie ? " (tie, 95% CI)" : ""}</b>
          {vs2 && c.secondary && (
            <span>vs {vs2.name}: {signed(c.secondary.klDeltaPct)} Public, {signed(c.secondary.chatDeltaPct)} Chat{c.secondary.chatTie ? " (tie)" : ""}, {c.secondary.diskSavedGib.toFixed(2)} GiB smaller</span>
          )}
        </div>
      )}
      {c?.detail && <p className="pcard__fine">{c.detail}</p>}
      {p.note && <p className="pcard__fine mono">{p.note}</p>}
    </>
  );
}

export default function ParetoChart() {
  const [metric, setMetric] = useState<Metric>("kl");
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
    if (next) void track("pareto_point_pinned", { point: next, metric });
  };
  const changeMetric = (k: Metric) => {
    setMetric(k);
    void track("pareto_metric_changed", { metric: k });
  };
  const plot = { metric, sel: pin, onHover: setHover, onPick };
  const meta = metric === "kl"
    ? `${PROTOCOL.publicTokens} tokens · ${TOKENS.sequences.toLocaleString("en-US")} × ${TOKENS.length}`
    : `${PROTOCOL.chatItems} chat items · ${PROTOCOL.chatTokens} response tokens · macro ${PROTOCOL.chatStrata}`;

  return (
    <div>
      <div className="bar">
        <fieldset className="seg" aria-label="KL evaluation set">
          {(Object.keys(METRIC_TEXT) as Metric[]).map((k) => (
            <button key={k} type="button" aria-pressed={metric === k} onClick={() => changeMetric(k)}>{METRIC_TEXT[k].tab}</button>
          ))}
        </fieldset>
        <span className="bar__meta">{meta} · metrics {METRICS_DATE}</span>
      </div>
      <div className="pareto">
        <div className="panel chart">
          <p className="chart__title">{METRIC_TEXT[metric].axis} <span className="chart__proto">{PROTOCOL.label}</span></p>
          <div className="legend" aria-hidden="true">
            <span><Glyph family="era" />EraLLM export</span>
            <span><Glyph family="ud" />Unsloth UD</span>
            <span><Glyph family="exl3" />ExLlamaV3</span>
            <span><Glyph family="ggml" />GGUF</span>
            <span><svg viewBox="0 0 18 12" className="legend__line"><path className="front" d="M0 6H18" /></svg>Measured Pareto frontier</span>
          </div>
          <Plot {...plot} narrow={false} />
          <Plot {...plot} narrow />
          <p className="chart__note">
            {metric === "kl"
              ? "EraLLM 4.2bpw vs UD-Q4_K_XL: −5.2% Public KL (0.047462 vs 0.050064) at 5.91 GiB smaller (27.85 vs 33.75 GiB)."
              : "EraLLM 4.2bpw vs UD-Q4_K_XL: +6.5% Chat macro KL (0.035512 vs 0.033355), outside the 95% CI. UD-Q4_K_XL sits on the Chat frontier."}
          </p>
        </div>
        <aside className={`panel pcard${p ? " is-point" : ""}`} aria-live="polite">
          {p ? <PointCard p={p} pinned={!hover && pin === p.id} onClear={() => setPin(null)} /> : <MethodCard />}
        </aside>
      </div>
    </div>
  );
}
