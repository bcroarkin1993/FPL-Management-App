import { lazy, Suspense } from "react";
import type { Data, Layout } from "plotly.js";
import { Skeleton } from "./ui";
import { usePhone } from "../lib/usePhone";

/** The house dark chart theme -- scripts/common/charts.py DARK_LAYOUT_BIG_TITLE. */
export const DARK_LAYOUT: Partial<Layout> = {
  paper_bgcolor: "#1a1a2e",
  plot_bgcolor: "#1a1a2e",
  font: { color: "#e0e0e0", size: 14 },
  title: { font: { size: 20, color: "#ffffff" }, x: 0.5 },
  xaxis: { gridcolor: "#2a2a3e", zerolinecolor: "#2a2a3e", tickfont: { size: 13 } },
  yaxis: { gridcolor: "#2a2a3e", zerolinecolor: "#2a2a3e", tickfont: { size: 13 } },
  legend: { font: { color: "#e0e0e0" }, bgcolor: "rgba(0,0,0,0)" },
  hoverlabel: { bgcolor: "#16213e", font: { color: "#e0e0e0" } },
  margin: { l: 60, r: 20, t: 60, b: 50 },
};

// Plotly is ~1MB: loaded the first time a chart is drawn, not with the app.
const Plot = lazy(() => import("./PlotImpl"));

const titleText = (t: Layout["title"] | string | undefined): string | undefined =>
  typeof t === "string" ? t : t?.text;

/** The phone version of a layout (docs/design/mobile.md): the title leaves
 *  the plot (Plotly cannot wrap it, so a long one ran off the screen) and is
 *  drawn above it as text; tighter margins and type; a horizontal legend. */
function phoneLayout(layout: Partial<Layout>): Partial<Layout> {
  const m = layout.margin ?? {};
  const axis = (a: Partial<Layout["xaxis"]> | undefined) => ({ ...a, tickfont: { ...a?.tickfont, size: 11 }, automargin: true });
  return {
    ...layout,
    title: { text: "" },
    font: { ...DARK_LAYOUT.font, ...layout.font, size: 12 },
    margin: { l: Math.min(m.l ?? 60, 44), r: Math.min(m.r ?? 20, 12), t: Math.min(m.t ?? 60, 28), b: Math.min(m.b ?? 50, 44), pad: 0 },
    xaxis: axis(layout.xaxis as Partial<Layout["xaxis"]>),
    yaxis: axis(layout.yaxis as Partial<Layout["yaxis"]>),
    ...(layout.yaxis2 ? { yaxis2: axis(layout.yaxis2 as Partial<Layout["yaxis"]>) } : {}),
    legend: { ...DARK_LAYOUT.legend, ...layout.legend, orientation: "h", x: 0, xanchor: "left", y: 1.02, yanchor: "bottom", font: { color: "#e0e0e0", size: 11 } },
  };
}

/** ``modebar={false}`` hides Plotly's hover toolbar, which otherwise sits
 *  over a chart's top-right corner -- where a leader board's top value is.
 *  On a phone it is always off: there is no hover, and it covers the data. */
export default function Chart({ data, layout, height = 460, modebar = true }: { data: Data[]; layout: Partial<Layout>; height?: number; modebar?: boolean }) {
  const phone = usePhone();
  const merged = { ...DARK_LAYOUT, ...layout };
  const title = titleText(layout.title as Layout["title"] | string | undefined);
  return (
    <Suspense fallback={<Skeleton label="Drawing chart…" />}>
      {phone && title && <div className="mb-1 text-[15px] font-semibold leading-snug text-white">{title.replace(/<[^>]+>/g, " ")}</div>}
      <Plot data={data}
        layout={phone ? { ...phoneLayout(merged), height: Math.max(240, Math.round(height * 0.7)) } : { ...merged, height }}
        modebar={modebar && !phone} />
    </Suspense>
  );
}
