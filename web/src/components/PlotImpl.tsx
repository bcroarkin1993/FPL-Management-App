import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";
import type { Data, Layout } from "plotly.js";

export default function PlotImpl({ data, layout, modebar = true }: { data: Data[]; layout: Partial<Layout>; modebar?: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    Plotly.react(el, data, layout, { displaylogo: false, responsive: true, displayModeBar: modebar ? "hover" : false });
  }, [data, layout, modebar]);
  useEffect(() => {
    const el = ref.current;
    return () => {
      if (el) Plotly.purge(el);
    };
  }, []);
  return <div ref={ref} className="w-full overflow-hidden rounded-lg border border-border" />;
}
