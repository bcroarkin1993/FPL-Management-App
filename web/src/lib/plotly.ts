/**
 * The single place Plotly is imported: a partial bundle of exactly the trace
 * types the app draws, not the prebuilt 4.7 MB dist that ships 3D, maps and
 * every other trace. Adding a trace type is one line in `register()` below
 * (an unregistered type renders an empty chart, silently -- so register it).
 */
import Plotly from "plotly.js/lib/core";
import bar from "plotly.js/lib/bar";
import box from "plotly.js/lib/box";
import pie from "plotly.js/lib/pie";

// scatter is registered by core itself.
Plotly.register([bar, box, pie]);

export default Plotly;
