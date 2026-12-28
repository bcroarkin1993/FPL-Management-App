import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router";
import { QueryClient } from "@tanstack/react-query";
import { PersistQueryClientProvider } from "@tanstack/react-query-persist-client";
import { createAsyncStoragePersister } from "@tanstack/query-async-storage-persister";
import { del as idbDel, get as idbGet, set as idbSet } from "idb-keyval";
import App from "./App";
import "./lib/reach"; // wires TanStack's onlineManager to the server, before any query runs
import "./index.css";

/** How long a saved copy of a page's data may be shown while offline. */
const KEEP_MS = 7 * 24 * 60 * 60 * 1000;

// One cache for every request. A minute of staleness matches the server's own
// short caches (My Week 120s, bootstrap 300s): returning to a page shows the
// cached answer at once and refreshes it behind the scenes.
//
// The cache is also saved to IndexedDB (not localStorage: the Projections Hub
// alone can pass its ~5MB), so when the Mac running the app is asleep the
// phone still opens on the last data it loaded, under the Layout's Offline
// banner. gcTime must cover the saved copy's age, or restored data is dropped
// from memory before it is shown. Writes are never saved or replayed
// (networkMode "always": a write fails at once when offline, see lib/reach.ts).
const queryClient = new QueryClient({
  defaultOptions: {
    queries: { staleTime: 60_000, gcTime: KEEP_MS, refetchOnWindowFocus: false, retry: 1 },
    mutations: { networkMode: "always" },
  },
});

const persister = createAsyncStoragePersister({
  storage: { getItem: idbGet, setItem: idbSet, removeItem: idbDel },
  key: "fpl-query-cache",
  throttleTime: 2_000,
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <PersistQueryClientProvider
      client={queryClient}
      persistOptions={{
        persister,
        maxAge: KEEP_MS,
        // A new build may reshape responses: never show one build's saved
        // data to another.
        buster: __BUILD_ID__,
        dehydrateOptions: {
          shouldDehydrateQuery: (q) => q.state.status === "success",
          shouldDehydrateMutation: () => false,
        },
      }}
    >
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </PersistQueryClientProvider>
  </StrictMode>,
);

// The service worker (public/sw.js) keeps the page shell loadable with no
// server. Production builds only: under Vite's dev server it would cache
// modules that hot reload replaces.
if (import.meta.env.PROD && "serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/sw.js").catch(() => {
      /* no service worker: the app still works online */
    });
  });
}
