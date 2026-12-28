/* The page shell, kept loadable when the Mac running the app is asleep.
 *
 * Data is NOT cached here: /api/* always goes to the network, and the last
 * good answers live in TanStack Query's saved cache (main.tsx, lib/reach.ts),
 * which knows how old each one is and says so. This file only makes sure that
 * with no server the phone still gets index.html and the JS/CSS to run it.
 *
 *   navigations   network first, cached index.html after NAV_TIMEOUT_MS or on
 *                 failure (a sleeping Mac hangs rather than refusing)
 *   /assets/*     cache first: Vite hashes the names, so a file never changes
 *   other files   network first, cache as fallback (manifest, icons)
 *
 * This script is the same for every build, so it is not reinstalled on a
 * deploy. Instead, whenever a navigation brings an index.html different from
 * the cached one, the new build's assets (sw-assets.json, written by
 * vite.config.ts) are fetched and the old build's are dropped.
 * See docs/design/live-app.md.
 */
const CACHE = "fpl-shell";
const NAV_TIMEOUT_MS = 4000;
const CORE = ["/index.html", "/manifest.json", "/icon-192.png", "/apple-touch-icon.png"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    (async () => {
      await refresh(await caches.open(CACHE));
      await self.skipWaiting();
    })(),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      for (const name of await caches.keys()) if (name !== CACHE) await caches.delete(name);
      await self.clients.claim();
    })(),
  );
});

/** Cache this build's shell and assets; drop assets no longer in the build. */
async function refresh(cache) {
  await Promise.all(
    CORE.map((u) =>
      fetch(u, { cache: "no-store" })
        .then((r) => (r.ok ? cache.put(u, r) : undefined))
        .catch(() => undefined),
    ),
  );
  let list = null;
  try {
    const r = await fetch("/sw-assets.json", { cache: "no-store" });
    if (r.ok) list = await r.json();
  } catch {
    /* offline: keep what is cached */
  }
  if (!list || !Array.isArray(list.assets)) return;
  const want = new Set(list.assets);
  const have = new Set((await cache.keys()).map((r) => new URL(r.url).pathname));
  await Promise.all([...want].filter((a) => !have.has(a)).map((a) => cache.add(a).catch(() => undefined)));
  for (const req of await cache.keys()) {
    const path = new URL(req.url).pathname;
    if (path.startsWith("/assets/") && !want.has(path)) await cache.delete(req);
  }
}

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname === "/api" || url.pathname.startsWith("/api/")) return; // data: never here
  if (url.pathname === "/sw.js") return;

  if (req.mode === "navigate") event.respondWith(navigate(event));
  else if (url.pathname.startsWith("/assets/")) event.respondWith(cacheFirst(req));
  else event.respondWith(networkFirst(req));
});

async function navigate(event) {
  const cache = await caches.open(CACHE);
  const net = fetch(event.request);
  // Keep the cached shell current, off the page's critical path.
  event.waitUntil(
    net
      .then(async (res) => {
        if (!res.ok || !(res.headers.get("content-type") || "").includes("text/html")) return;
        const fresh = await res.clone().text();
        const old = await cache.match("/index.html");
        const changed = !old || (await old.text()) !== fresh;
        await cache.put("/index.html", res.clone());
        if (changed) await refresh(cache); // a new build went live
      })
      .catch(() => undefined),
  );
  const timeout = new Promise((resolve) => setTimeout(resolve, NAV_TIMEOUT_MS, null));
  try {
    const res = await Promise.race([net, timeout]);
    // A 502 from `tailscale serve` (Mac up, service down) also falls back.
    if (res && res.ok) return res;
  } catch {
    /* unreachable */
  }
  const cached = await cache.match("/index.html");
  return cached || net; // nothing cached yet: all we can do is wait
}

async function cacheFirst(req) {
  const cache = await caches.open(CACHE);
  const hit = await cache.match(req);
  if (hit) return hit;
  const res = await fetch(req);
  if (res.ok) await cache.put(req, res.clone());
  return res;
}

async function networkFirst(req) {
  const cache = await caches.open(CACHE);
  try {
    const res = await fetch(req);
    if (res.ok) await cache.put(req, res.clone());
    return res;
  } catch (e) {
    const hit = await cache.match(req);
    if (hit) return hit;
    throw e;
  }
}
