import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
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
