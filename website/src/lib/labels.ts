// Deterministic greedy label placement for scatter charts. Pure and synchronous, so the server render and the
// hydrated island produce identical output. Text widths are estimated from per-glyph advance tables (no DOM).

export type Anchor = "start" | "middle" | "end";

export interface LabelInput {
  id: string;
  /** Marker centre in SVG units. */
  x: number;
  y: number;
  /** First line (bold) and optional second line (mono). */
  text: string;
  sub?: string;
  size: number;
  subSize?: number;
  /** Required labels are always placed (least-overlap fallback); optional ones are dropped when nothing is free. */
  required?: boolean;
  /** Candidate preference, best first, by direction: E W N S NE SE NW SW. Defaults to that order. */
  prefer?: Dir[];
}

export type Dir = "E" | "W" | "N" | "S" | "NE" | "SE" | "NW" | "SW";
const DIRS: Dir[] = ["E", "W", "N", "S", "NE", "SE", "NW", "SW"];

export interface Placed {
  id: string;
  /** Baseline of the first line. */
  x: number;
  y: number;
  anchor: Anchor;
  subY: number;
}

export interface Box { x0: number; y0: number; x1: number; y1: number }
export type Segment = [number, number, number, number];

interface Options {
  bounds: Box;
  /** Every marker on the chart, labelled or not. Defaults to the label anchors. */
  markers?: { x: number; y: number }[];
  /** Marker exclusion radius. */
  markerR: number;
  /** Extra rectangles labels must avoid (axis titles, annotations). */
  keepOut?: Box[];
  /** Series and frontier segments; crossing one costs `lineCost`. */
  segments?: Segment[];
  lineCost?: number;
  subGap?: number;
}

// Advance widths in em for a system sans-serif at weight 600 and a monospace face, calibrated against getBBox in
// Chrome on macOS (SF Pro / SF Mono) and rounded up so Linux and Windows fallbacks stay inside the boxes.
const NARROW = new Set([..."iljI.,:;'!| "]);
const SLIM = new Set([..."rtf-()/·"]);
function sansEm(ch: string): number {
  if (NARROW.has(ch)) return 0.3;
  if (SLIM.has(ch)) return 0.4;
  if (ch === "_") return 0.6;
  if (ch >= "0" && ch <= "9") return 0.62;
  if (ch === "W" || ch === "M") return 0.88;
  if (ch === "m" || ch === "w") return 0.78;
  if (ch >= "A" && ch <= "Z") return 0.74;
  return 0.55;
}
export function textWidth(s: string, size: number, mono = false): number {
  if (mono) return s.length * size * 0.62;
  let w = 0;
  for (const ch of s) w += sansEm(ch);
  return w * size;
}

const overlap = (a: Box, b: Box) => Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0)) * Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
const inside = (a: Box, b: Box) => a.x0 >= b.x0 && a.x1 <= b.x1 && a.y0 >= b.y0 && a.y1 <= b.y1;

function segHitsBox([x1, y1, x2, y2]: Segment, b: Box): boolean {
  // Liang-Barsky clip of the segment against the box.
  let t0 = 0, t1 = 1;
  const dx = x2 - x1, dy = y2 - y1;
  const p = [-dx, dx, -dy, dy], q = [x1 - b.x0, b.x1 - x1, y1 - b.y0, b.y1 - y1];
  for (let i = 0; i < 4; i++) {
    const pi = p[i]!, qi = q[i]!;
    if (pi === 0) { if (qi < 0) return false; continue; }
    const r = qi / pi;
    if (pi < 0) { if (r > t1) return false; if (r > t0) t0 = r; } else { if (r < t0) return false; if (r < t1) t1 = r; }
  }
  return true;
}

function circleBox(cx: number, cy: number, r: number): Box {
  return { x0: cx - r, y0: cy - r, x1: cx + r, y1: cy + r };
}

/** Place labels greedily: required ones first, then the most crowded. Returns placements and the boxes used. */
export function placeLabels(items: LabelInput[], opt: Options): { placed: Record<string, Placed>; boxes: Box[] } {
  const subGap = opt.subGap ?? 13;
  const lineCost = opt.lineCost ?? 6;
  const markers = (opt.markers ?? items).map((it) => circleBox(it.x, it.y, opt.markerR));
  const taken: Box[] = [...(opt.keepOut ?? [])];
  const placed: Record<string, Placed> = {};
  const crowd = (it: LabelInput) => items.filter((o) => o !== it && Math.hypot(o.x - it.x, o.y - it.y) < 60).length;
  const order = [...items].sort((a, b) => Number(!!b.required) - Number(!!a.required) || crowd(b) - crowd(a) || a.x - b.x);

  for (const it of order) {
    // Glyph box plus a 2-unit pad for the white halo: ascent ~1.0 em above the baseline, descent ~0.22 em.
    const w = Math.max(textWidth(it.text, it.size), it.sub ? textWidth(it.sub, it.subSize ?? 10.5, true) : 0) + 4;
    const asc = it.size + 2, desc = (it.sub ? subGap + (it.subSize ?? 10.5) * 0.22 : it.size * 0.22) + 2;
    const h = asc + desc;
    const r = opt.markerR + 2;
    let best: { cost: number; p: Placed; box: Box } | null = null;
    // Candidate ring: right, left, above, below, then the four diagonals; each at three distances.
    // Optional labels stay within the first two rings so they never drift away from their marker.
    for (const [ring, ext] of (it.required ? [[0, 0], [1, 7], [2, 15]] : [[0, 0], [1, 7]]) as [number, number][]) {
      const cands: [number, number, Anchor, number][] = [
        [it.x + r + ext, it.y - h / 2 + asc, "start", 0],
        [it.x - r - ext, it.y - h / 2 + asc, "end", 1],
        [it.x, it.y - r - ext - desc, "middle", 2],
        [it.x, it.y + r + ext + asc, "middle", 3],
        [it.x + r * 0.7 + ext, it.y - r * 0.7 - ext - desc, "start", 4],
        [it.x + r * 0.7 + ext, it.y + r * 0.7 + ext + asc, "start", 5],
        [it.x - r * 0.7 - ext, it.y - r * 0.7 - ext - desc, "end", 6],
        [it.x - r * 0.7 - ext, it.y + r * 0.7 + ext + asc, "end", 7],
      ];
      for (const [bx, by, anchor, idx] of cands) {
        const pref = it.prefer ?? DIRS;
        const pi = pref.indexOf(DIRS[idx]!);
        const rank = pi === -1 ? pref.length + idx : pi;
        const x0 = anchor === "start" ? bx - 2 : anchor === "end" ? bx - w + 2 : bx - w / 2;
        const box = { x0, y0: by - asc, x1: x0 + w, y1: by + desc };
        if (!inside(box, opt.bounds)) continue;
        let hit = 0;
        for (const t of taken) hit += overlap(box, t);
        for (const mk of markers) hit += overlap(box, mk);
        if (hit > 0 && !it.required) continue;
        let lines = 0;
        for (const s of opt.segments ?? []) if (segHitsBox(s, box)) lines++;
        const cost = hit * 1000 + rank + ring * 9 + lines * lineCost;
        if (!best || cost < best.cost) best = { cost, p: { id: it.id, x: bx, y: by, anchor, subY: by + subGap }, box };
      }
      if (best && best.cost < 1000 && ring === 0 && best.cost < 9) break;
    }
    if (!best) continue;
    placed[it.id] = best.p;
    taken.push(best.box);
  }
  return { placed, boxes: taken };
}
