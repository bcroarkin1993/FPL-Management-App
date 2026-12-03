/**
 * The app's one colour language, ported from scripts/common/styled_tables.py
 * `value_rgb`. Keep the two identical: a value must be the same colour on
 * both frontends, or comparing them side by side is comparing the palettes.
 */

export function valueRgb(
  val: number | null | undefined,
  min: number,
  max: number,
  direction: "positive" | "negative" = "positive",
): string | null {
  if (val == null || !Number.isFinite(val) || !Number.isFinite(min) || !Number.isFinite(max) || max === min) {
    return null;
  }
  let ratio = (val - min) / (max - min);
  if (direction === "negative") ratio = 1 - ratio;
  ratio = Math.min(1, Math.max(0, ratio));
  // red (0) -> yellow (0.5) -> green (1); Math.trunc matches Python's int().
  let r: number, g: number, b: number;
  if (ratio <= 0.5) {
    const t = ratio / 0.5;
    r = Math.trunc(220 - 60 * t);
    g = Math.trunc(60 + 140 * t);
    b = 60;
  } else {
    const t = (ratio - 0.5) / 0.5;
    r = Math.trunc(160 - 120 * t);
    g = Math.trunc(200 + 20 * t);
    b = Math.trunc(60 + 40 * t);
  }
  return `rgb(${r},${g},${b})`;
}

export const STATUS_STYLE: Record<string, { icon: string; color: string }> = {
  ok: { icon: "✅", color: "#00ff87" },
  unknown: { icon: "❔", color: "#9ca3af" },
  warn: { icon: "⚠️", color: "#ffa502" },
  act: { icon: "❗", color: "#ff4757" },
};
