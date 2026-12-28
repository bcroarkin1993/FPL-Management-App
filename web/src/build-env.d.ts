/// <reference types="vite/client" />

/** Unique per `vite build` (vite.config.ts `define`). Busts the saved query
 *  cache, so one build's data is never shown to another. */
declare const __BUILD_ID__: string;
