import { defineConfig } from "@playwright/test";

/** Phone/laptop layout check (docs/design/mobile.md). Runs against an app
 *  that is already up: `./app` (default) or the live copy
 *  (FPL_E2E_URL=http://127.0.0.1:8110). Not part of `./app check`, which is
 *  offline: these pages load real data. Run with `./app mobile-check`. */
export default defineConfig({
  testDir: "e2e",
  outputDir: "e2e/.results",
  timeout: 150_000,
  workers: 3,
  reporter: [["list"]],
  use: { baseURL: process.env.FPL_E2E_URL ?? "http://127.0.0.1:5180", browserName: "chromium" },
  projects: [
    { name: "phone", use: { viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true, deviceScaleFactor: 2 } },
    { name: "laptop", use: { viewport: { width: 1440, height: 900 } } },
  ],
});
