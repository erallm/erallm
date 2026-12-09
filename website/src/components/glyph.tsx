import type { Family } from "../data/metrics";

/** Marker paths centred on (0,0). The same shapes appear in the chart and its legend. */
function star(r: number): string {
  let d = "";
  for (let i = 0; i < 10; i++) {
    const a = (Math.PI / 5) * i - Math.PI / 2;
    const rr = i % 2 ? r * 0.45 : r;
    d += `${i ? "L" : "M"}${(Math.cos(a) * rr).toFixed(2)},${(Math.sin(a) * rr).toFixed(2)}`;
  }
  return `${d}Z`;
}

export const markerPath: Record<Family, string> = {
  era: star(9),
  ud: "M-5,-5H5V5H-5Z",
  exl3: "M0,-6.5L6,4.5H-6Z",
  ggml: "M5.5,0A5.5,5.5 0 1,1 -5.5,0A5.5,5.5 0 1,1 5.5,0Z",
  ista: "M0,6.5L6,-4.5H-6Z",
};

export function Glyph({ family, hollow = false, className }: { family: Family; hollow?: boolean; className?: string }) {
  return (
    <svg className={className} viewBox="-10 -10 20 20" aria-hidden="true">
      <g className={`pt pt--${family}${hollow ? " pt--sweep" : ""}`}>
        <path className="mk" d={markerPath[family]} />
      </g>
    </svg>
  );
}

/** EraLLM mark: a bar joined to the left leg (l), two detached legs (m); turned 90 degrees it is an E. 28x21 grid. */
export const MARK_PATH = "M-14-10.5H14V-4.5H-8V10.5H-14ZM-3-2.5h6v11h-6ZM8-2.5h6v13h-6Z";

export function Mark({ className = "mark" }: { className?: string }) {
  return (
    <svg className={className} viewBox="-14 -10.5 28 21" aria-hidden="true">
      <path fill="currentColor" d={MARK_PATH} />
    </svg>
  );
}
