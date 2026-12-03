import { valueRgb } from "../lib/colors";

/** One player's forecast as a line, on the board-wide scale (`lo`/`hi`), so a
 *  flat 0.3 and a flat 6.0 do not draw alike. Fewer than two points is not a
 *  trajectory and draws nothing. Ported from the legacy `_sparkline_svg`. */
export default function Sparkline({ values, lo, hi, width = 64, height = 20 }: {
  values: (number | null)[];
  lo: number;
  hi: number;
  width?: number;
  height?: number;
}) {
  const pts = values.map((v, i) => [i, v] as const).filter((p): p is readonly [number, number] => p[1] != null && Number.isFinite(p[1]));
  if (pts.length < 2) return null;
  const span = hi - lo || 1;
  const steps = Math.max(values.length - 1, 1);
  const pad = 2.5;
  const x = (i: number) => pad + (width - 2 * pad) * (i / steps);
  const y = (v: number) => height - pad - (height - 2 * pad) * Math.min(1, Math.max(0, (v - lo) / span));
  const mean = pts.reduce((a, [, v]) => a + v, 0) / pts.length;
  const colour = valueRgb(mean, lo, hi) ?? "#9ca3af";
  const last = pts[pts.length - 1]!;
  return (
    <svg viewBox={`0 0 ${width} ${height}`} width={width} height={height} className="mx-auto block" aria-hidden>
      <polyline points={pts.map(([i, v]) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ")} fill="none" stroke={colour} strokeWidth={1.6} strokeLinejoin="round" strokeLinecap="round" />
      <circle cx={x(last[0])} cy={y(last[1])} r={2.2} fill={colour} />
    </svg>
  );
}
