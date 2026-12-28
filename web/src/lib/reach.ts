/**
 * Can the phone reach the app right now?
 *
 * The live copy runs on a MacBook. When it sleeps (lid closed on battery) a
 * request does not fail, it hangs, and a page waits on a spinner forever. This
 * module decides "unreachable" and hands it to TanStack Query's onlineManager:
 * while offline, queries PAUSE instead of failing, so a page keeps showing the
 * last data it had (restored from IndexedDB after a reload; see main.tsx) and
 * the Layout banner says how old it is. Once a probe of /api/ready succeeds,
 * paused queries resume on their own.
 *
 * Writes never pause and never queue: a claim acknowledgement or lineup
 * confirmation replayed hours later could act on a stale week. They fail at
 * once with OFFLINE_MESSAGE. See docs/design/live-app.md.
 */
import { onlineManager } from "@tanstack/react-query";

export const OFFLINE_MESSAGE =
  "Offline: the app isn't reachable (the Mac running it is asleep or on battery). Nothing was saved.";

/** How long a request may run before we check whether the server is there at
 *  all. Not a timeout: a slow page (Availability's first load, a claim search)
 *  keeps waiting as long as the probe answers. */
export const WATCHDOG_MS = 6_000;
/** A probe of /api/ready that takes longer than this means unreachable. */
export const PROBE_TIMEOUT_MS = 4_000;
/** While offline, probe this often (and on focus / visibility / network). */
const RETRY_MS = 15_000;

let reachable = true;
let offlineSince: number | null = null;
let retryTimer: ReturnType<typeof setTimeout> | undefined;
const listeners = new Set<() => void>();

function notify() {
  listeners.forEach((l) => l());
  onlineManager.setOnline(isOnline());
}

function isOnline() {
  const net = typeof navigator === "undefined" ? true : navigator.onLine !== false;
  return net && reachable;
}

export function subscribeReach(l: () => void) {
  listeners.add(l);
  return () => listeners.delete(l);
}

/** null while reachable; else when we first saw it unreachable (ms epoch). */
export function getOfflineSince() {
  return offlineSince;
}

export function markReachable() {
  if (reachable) return;
  reachable = true;
  offlineSince = null;
  clearTimeout(retryTimer);
  notify();
}

export function markUnreachable() {
  if (!reachable) return;
  reachable = false;
  offlineSince = Date.now();
  notify();
  scheduleRetry();
}

function scheduleRetry() {
  clearTimeout(retryTimer);
  retryTimer = setTimeout(async () => {
    if (!(await probe())) scheduleRetry();
  }, RETRY_MS);
}

/** Does /api/ready answer within PROBE_TIMEOUT_MS? Updates the state. */
export async function probe(): Promise<boolean> {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), PROBE_TIMEOUT_MS);
  try {
    const r = await fetch("/api/ready", { cache: "no-store", signal: ctl.signal });
    const ok = r.ok && (await r.json())?.ok === true;
    if (ok) markReachable();
    else markUnreachable();
    return ok;
  } catch {
    markUnreachable();
    return false;
  } finally {
    clearTimeout(t);
  }
}

/** A gateway status from `tailscale serve` (the Mac is up, the service is
 *  not), as opposed to the API's own JSON 503 ("could not check"). */
export function isGatewayFailure(status: number) {
  return status === 502 || status === 504;
}

// TanStack's onlineManager defaults to navigator.onLine only, which stays true
// while the Mac sleeps. Replace its listener with one that also counts the
// server. Probing on focus means reopening the home-screen app re-checks at once.
onlineManager.setEventListener((setOnline) => {
  const recheck = () => { if (!reachable) void probe(); else setOnline(isOnline()); };
  const onVisible = () => { if (document.visibilityState === "visible") recheck(); };
  window.addEventListener("online", recheck);
  window.addEventListener("offline", recheck);
  window.addEventListener("focus", recheck);
  document.addEventListener("visibilitychange", onVisible);
  return () => {
    window.removeEventListener("online", recheck);
    window.removeEventListener("offline", recheck);
    window.removeEventListener("focus", recheck);
    document.removeEventListener("visibilitychange", onVisible);
  };
});

// Check once at startup. Saved data under a minute old makes no request, so
// without this a phone reopened just after the Mac slept would show no banner
// until something refetched.
void probe();
