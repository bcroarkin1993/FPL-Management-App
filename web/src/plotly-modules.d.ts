// The partial-bundle entry points have no published types. Core is typed as
// the full Plotly namespace (same API, fewer registered traces); each trace
// module is an opaque registrable.
declare module "plotly.js/lib/core" {
  import Plotly from "plotly.js";
  const core: typeof Plotly & { register(modules: unknown[]): void };
  export default core;
}
declare module "plotly.js/lib/*" {
  const traceModule: unknown;
  export default traceModule;
}
