import { useEffect, useState, type MouseEvent } from "react";
import { comparisons, familyLabel, points, FAMILIES, METRICS_DATE, PROTOCOL, TOKENS, type Family, type Metric, type Point } from "../data/metrics";
import { track } from "../lib/analytics";
import { placeLabels, type Box, type Dir, type Segment } from "../lib/labels";
import { Glyph, markerPath } from "../components/glyph";

const METRIC_TEXT: Record<Metric, { tab: string; axis: string; short: string }> = {
  kl: { tab: "Public 530k", axis: "Public 530k KL", short: "Public KL" },
  chatKl: { tab: "Chat 152i", axis: "Chat 152i macro KL", short: "Chat KL" },
};

const byId = Object.fromEntries(points.map((p) => [p.id, p])) as Record<string, Point>;
const gib = (v: number | null) => (v == null ? "n/a" : `${v.toFixed(2)} GiB`);
const signed = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v).toFixed(1)}%`;
const count = (f: Family) => points.filter((p) => p.family === f).length;
/** Baselines named by a published comparison: always labelled, also on the narrow chart. */
const PAIRED = new Set(Object.values(comparisons).flatMap((c) => [c.versus, ...(c.secondary ? [c.secondary.versus] : [])]));
const isEra = (p: Point) => p.kind === "export";
/** EraLLM is the lower-left frontier, so the space below and left of its points is empty: label there first. */
const ERA_PREFER: Dir[] = ["SW", "W", "S", "SE", "E", "NW", "N", "NE"];

/** Measured Pareto frontier: points no other point beats on both axes (smaller and lower KL). */
function frontier(pts: Point[], metric: Metric): Point[] {
  const out: Point[] = [];
  let best = Infinity;
  for (const p of [...pts].sort((a, b) => a.disk - b.disk)) if (p[metric] < best) { out.push(p); best = p[metric]; }
  return out;
}

interface PlotArgs { metric: Metric; narrow: boolean; sel: string | null; hot: string | null; onHover: (id: string | null) => void; onPick: (id: string) => void }

function Plot({ metric, narrow, sel, hot, onHover, onPick }: PlotArgs) {
  const W = narrow ? 360 : 640;
  const H = narrow ? 440 : 540;
  const m = { t: 14, r: narrow ? 10 : 16, b: 44, l: narrow ? 44 : 56 };
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  // Shared axes for both metrics, so toggling moves points rather than rescaling the frame.
  const xd: [number, number] = [10, 58];
  const xstep = narrow ? 10 : 5;
  const yd = [Math.log(0.0135), Math.log(0.26)] as const;
  const X = (v: number) => m.l + ((v - xd[0]) / (xd[1] - xd[0])) * iw;
  const Y = (v: number) => m.t + ih - ((Math.log(v) - yd[0]) / (yd[1] - yd[0])) * ih;
  const yt = narrow ? [0.02, 0.03, 0.05, 0.1, 0.2] : [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.15, 0.2];
  const xt: number[] = [];
  for (let v = Math.ceil(xd[0] / xstep) * xstep; v <= xd[1]; v += xstep) xt.push(v);
  const xy = (p: Point): [number, number] => [X(p.disk), Y(p[metric])];
  const series = FAMILIES.map((f) => points.filter((p) => p.family === f).sort((a, b) => a.disk - b.disk));
  const hotFam = hot ? byId[hot]?.family : undefined;
  // Baselines first, EraLLM on top. Static order: moving a hovered node in the DOM would fire a spurious pointerleave.
  const order = [...points].sort((a, b) => Number(isEra(a)) - Number(isEra(b)));
  const front = frontier(points, metric).map(xy);
  const right = m.l + iw;
  const f0 = front[0]!, fk = front[front.length - 1]!;
  const dominated = [[f0[0], m.t], ...front, [right, fk[1]], [right, m.t]].map(([x, y]) => `${x!.toFixed(1)},${y!.toFixed(1)}`).join(" ");
  const pathOf = (pts: [number, number][]) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");
  const segments: Segment[] = [];
  for (const s of [...series.map((ps) => ps.map(xy)), front]) {
    for (let i = 1; i < s.length; i++) segments.push([s[i - 1]![0], s[i - 1]![1], s[i]![0], s[i]![1]]);
  }
  // Pointer hit testing picks the nearest marker within R, so overlapping hit areas never let a later-painted point intercept an earlier one.
  const R = narrow ? 12 : 10;
  const nearest = (e: MouseEvent<SVGSVGElement>): string | null => {
    const ctm = e.currentTarget.getScreenCTM();
    if (!ctm) return null;
    const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(ctm.inverse());
    let best: string | null = null;
    let bd = R * R;
    for (const p of points) {
      const [x, y] = xy(p);
      const d = (x - q.x) ** 2 + (y - q.y) ** 2;
      if (d <= bd) { bd = d; best = p.id; }
    }
    return best;
  };
  const onMove = (e: MouseEvent<SVGSVGElement>) => {
    const id = nearest(e);
    e.currentTarget.classList.toggle("is-over", id != null);
    onHover(id);
  };
  const onLeave = (e: MouseEvent<SVGSVGElement>) => { e.currentTarget.classList.remove("is-over"); onHover(null); };
  const onTap = (e: MouseEvent<SVGSVGElement>) => { const id = nearest(e); if (id) onPick(id); };
  const keepOut: Box[] = narrow ? [] : [{ x0: right - 150, y0: m.t, x1: right, y1: m.t + 40 }];
  const text = (p: Point) => (isEra(p) && !narrow ? `EraLLM ${p.short}` : p.short);
  const sub = (p: Point) => (isEra(p) && !narrow ? `${p.disk.toFixed(2)} GiB · ${p[metric].toFixed(4)}` : undefined);
  const { placed } = placeLabels(
    points.filter((p) => !narrow || isEra(p) || PAIRED.has(p.id)).map((p) => {
      const [x, y] = xy(p);
      return { id: p.id, x, y, text: text(p), sub: sub(p), size: isEra(p) ? (narrow ? 11.5 : 12.5) : narrow ? 10.5 : 11, subSize: 10.5, required: isEra(p) || (!narrow && PAIRED.has(p.id)), prefer: isEra(p) ? ERA_PREFER : undefined };
    }),
    { bounds: { x0: m.l + 2, y0: 2, x1: W - 2, y1: m.t + ih - 2 }, markerR: narrow ? 7 : 8, markers: points.map((p) => ({ x: xy(p)[0], y: xy(p)[1] })), keepOut, segments, lineCost: 30 },
  );

  return (
    // oxlint-disable-next-line jsx-a11y/click-events-have-key-events, jsx-a11y/no-noninteractive-element-interactions -- pointer hit testing only; each point is a focusable role="button" with Enter/Space.
    <svg viewBox={`0 0 ${W} ${H}`} className={`${narrow ? "chart__narrow" : "chart__wide"}${hotFam ? ` has-hot hot--${hotFam}` : ""}`}
      // oxlint-disable-next-line jsx-a11y/prefer-tag-over-role -- SVG cannot contain <fieldset>; role="group" names the focusable points.
      role="group"
      aria-label={`${METRIC_TEXT[metric].axis} against disk footprint, log scale, ${points.length} checkpoints. Tab moves between points.`}
      onPointerMove={onMove} onPointerLeave={onLeave} onClick={onTap}>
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
      <path className="front" d={pathOf(front)} />
      {series.map((s) => s.length > 1 && s[0] && (
        <path key={s[0].family} className={`ser ser--${s[0].family}`} d={pathOf(s.map(xy))} />
      ))}
      {order.map((p) => {
        const [cx, cy] = xy(p);
        const pick = () => onPick(p.id);
        return (
          <g key={p.id} className={`pt pt--${p.family}${p.id === sel ? " is-sel" : ""}${p.id === hot ? " is-hot" : ""}`}
            transform={`translate(${cx.toFixed(1)},${cy.toFixed(1)})`} tabIndex={0}
            // oxlint-disable-next-line jsx-a11y/prefer-tag-over-role -- SVG cannot contain <button>; this <g> handles Enter and Space itself.
            role="button"
            aria-label={`${p.name}: ${gib(p.disk)}, ${METRIC_TEXT[metric].axis} ${p[metric].toFixed(6)}`} aria-pressed={p.id === sel}
            onFocus={() => onHover(p.id)} onBlur={() => onHover(null)}
            onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } }}>
            <circle className="ring" r={12} />
            <path className="mk" d={markerPath[p.family]} />
          </g>
        );
      })}
      <g className="lbls" aria-hidden="true">
        {order.map((p) => {
          const L = placed[p.id];
          if (!L) return null;
          const s = sub(p);
          return (
            <g key={p.id} className={`lbl-g lbl-g--${p.family}`}>
              <text className={`lbl lbl--${p.family}`} x={L.x.toFixed(1)} y={L.y.toFixed(1)} textAnchor={L.anchor}>{text(p)}</text>
              {s && <text className="lbl-sub" x={L.x.toFixed(1)} y={L.subY.toFixed(1)} textAnchor={L.anchor}>{s}</text>}
            </g>
          );
        })}
      </g>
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
        <div><dt>Chat 152i</dt><dd>{PROTOCOL.chatItems} items, {PROTOCOL.chatTokens} response tokens, equal-weighted macro over {PROTOCOL.chatStrataList}</dd></div>
        <div><dt>Disk</dt><dd>all runnable weights, PLE included</dd></div>
        <div><dt>Parity</dt><dd>{PROTOCOL.parity}</dd></div>
      </dl>
      <p className="pcard__hint">Hover a point to preview it; click or tap to pin it.</p>
    </>
  );
}

/** Disk footprint difference in GiB, computed from raw bytes before rounding when both sides carry byte totals. */
function diskDiffGib(larger: Point, smaller: Point): number {
  if (larger.diskBytes != null && smaller.diskBytes != null) {
    return (larger.diskBytes - smaller.diskBytes) / 1024 ** 3;
  }
  return larger.disk - smaller.disk;
}

/** For a baseline: the EraLLM export with the lowest KL among those smaller on disk and lower in KL. */
function dominatedBy(p: Point, metric: Metric): Point | undefined {
  return points.filter((e) => isEra(e) && diskDiffGib(p, e) > 0 && e[metric] < p[metric]).sort((a, b) => a[metric] - b[metric])[0];
}

function PointCard({ p, metric, pinned, onClear }: { p: Point; metric: Metric; pinned: boolean; onClear: () => void }) {
  const c = comparisons[p.id];
  const dom = isEra(p) ? undefined : dominatedBy(p, metric);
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
      {!isEra(p) && (
        <div className={`pcard__vs${dom ? "" : " is-open"}`}>
          {dom ? (
            <>
              <span>{METRIC_TEXT[metric].tab}: dominated by {dom.name}</span>
              <b>{signed(((dom[metric] - p[metric]) / p[metric]) * 100)} {METRIC_TEXT[metric].short}, {diskDiffGib(p, dom).toFixed(2)} GiB smaller</b>
            </>
          ) : (
            <span>{METRIC_TEXT[metric].tab}: no EraLLM export is both smaller and lower in KL.</span>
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
  const plot = { metric, sel: pin, hot: shown, onHover: setHover, onPick };
  const meta = metric === "kl"
    ? `${PROTOCOL.publicTokens} tokens · ${TOKENS.sequences.toLocaleString("en-US")} × ${TOKENS.length}`
    : `${PROTOCOL.chatItems} chat items · ${PROTOCOL.chatTokens} response tokens · macro over ${PROTOCOL.chatStrata}`;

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
            {FAMILIES.map((f) => (
              <span key={f} className={f === "era" ? "legend__era" : undefined}><Glyph family={f} />{f === "era" ? "EraLLM v2" : familyLabel[f]}<i>{count(f)}</i></span>
            ))}
            <span><svg viewBox="0 0 18 12" className="legend__line"><path className="front" d="M0 6H18" /></svg>Measured Pareto frontier</span>
          </div>
          <Plot {...plot} narrow={false} />
          <Plot {...plot} narrow />
          <p className="chart__note">
            {metric === "kl"
              ? "All 17 baselines are dominated on Public 530k: each has an EraLLM export that is smaller and lower in KL. At iso-disk, 5.1bpw is 32.6% below UD-Q4_K_XL (0.033720 vs 0.050064, 33.48 vs 33.75 GiB)."
              : "On Chat 152i, two baselines stay on the frontier: UD-Q5_K_XL (0.024083 at 40.23 GiB, 0.10 GiB under 6.1bpw) and Q8_0, which 6.1bpw ties within the 95% CI at 15.54 GiB smaller. 4.2bpw trails UD-Q4_K_XL by 6.5% (outside the 95% CI)."}
          </p>
        </div>
        <aside className={`panel pcard${p ? " is-point" : ""}`} aria-live="polite">
          {p ? <PointCard p={p} metric={metric} pinned={!hover && pin === p.id} onClear={() => setPin(null)} /> : <MethodCard />}
        </aside>
      </div>
    </div>
  );
}
