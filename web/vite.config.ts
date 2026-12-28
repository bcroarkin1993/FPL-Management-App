import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// One id per build: busts the saved query cache (main.tsx) and names the
// service worker's cache, so a deploy never mixes two builds' files or data.
const BUILD_ID = Date.now().toString(36);

/** Writes `sw-assets.json` beside the build: every hashed file under /assets,
 *  so the service worker (public/sw.js) can precache them all, the lazily
 *  loaded chart chunk included, and a page opened offline still draws. */
function swAssetList(): Plugin {
  return {
    name: "sw-asset-list",
    apply: "build",
    generateBundle(_options, bundle) {
      const assets = Object.keys(bundle)
        .filter((f) => f.startsWith("assets/") && !f.endsWith(".map"))
        .map((f) => "/" + f)
        .sort();
      this.emitFile({
        type: "asset",
        fileName: "sw-assets.json",
        source: JSON.stringify({ build: BUILD_ID, assets }),
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), swAssetList()],
  // plotly.js's source (unlike its prebuilt dists) references Node's `global`.
  // Unshimmed, `lib/core` throws on import and every chart renders blank while
  // `npm run build` passes -- the error is only raised at runtime. `define`
  // covers the build; optimizeDeps covers the dev server's pre-bundled deps.
  define: { global: "globalThis", __BUILD_ID__: JSON.stringify(BUILD_ID) },
  optimizeDeps: { esbuildOptions: { define: { global: "globalThis" } } },
  resolve: {
    alias: {
      // plotly.js's registry requires the maplibre stylesheet inside an
      // `if (map trace)` branch the bundler cannot see; no map trace is
      // registered in src/lib/plotly.ts, so it would ship for nothing.
      "maplibre-gl/dist/maplibre-gl.css": "/src/lib/shims/empty.css",
    },
  },
  server: {
    // Loopback only: the API has no authentication (local, single user).
    host: "127.0.0.1",
    // Not 5173/8000: Personal Finance's live service holds those here. Strict,
    // so a busy port fails loudly instead of drifting to one that proxies to
    // somebody else's API.
    port: 5180,
    strictPort: true,
    // Same-origin proxy, so the browser never makes a cross-origin call and
    // the API needs no CORS configuration.
    proxy: {
      "/api": { target: `http://127.0.0.1:${process.env.FPL_API_PORT ?? 8100}` },
    },
  },
  build: { outDir: "dist", sourcemap: true },
});
