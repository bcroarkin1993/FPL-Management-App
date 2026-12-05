import { lazy, Suspense } from "react";
import type { Data, Layout } from "plotly.js";
import { Skeleton } from "./ui";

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

/** ``modebar={false}`` hides Plotly's hover toolbar, which otherwise sits
 *  over a chart's top-right corner -- where a leader board's top value is. */
export default function Chart({ data, layout, height = 460, modebar = true }: { data: Data[]; layout: Partial<Layout>; height?: number; modebar?: boolean }) {
  return (
    <Suspense fallback={<Skeleton label="Drawing chart…" />}>
      <Plot data={data} layout={{ ...DARK_LAYOUT, ...layout, height }} modebar={modebar} />
    </Suspense>
  );
}
