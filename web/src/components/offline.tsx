import { useEffect, useState, useSyncExternalStore } from "react";
import { useQueryClient, useIsFetching } from "@tanstack/react-query";
import { WifiOff, RefreshCw } from "lucide-react";
import { getOfflineSince, probe, subscribeReach } from "../lib/reach";

/** Saved data older than this, shown while a refresh runs, is labelled too:
 *  a page reopened after a day must not pass yesterday's numbers off as live. */
const OLD_MS = 15 * 60 * 1000;

/** The oldest data on screen: the earliest `dataUpdatedAt` among queries a
 *  mounted component is watching. 0 when nothing on screen has data. */
function useOldestShown(): number {
  const qc = useQueryClient();
  const read = () => {
    let oldest = 0;
    for (const q of qc.getQueryCache().findAll({ type: "active" })) {
      const t = q.state.dataUpdatedAt;
      if (q.state.data !== undefined && t > 0 && (oldest === 0 || t < oldest)) oldest = t;
    }
    return oldest;
  };
  return useSyncExternalStore((cb) => qc.getQueryCache().subscribe(cb), read, read);
}

export function when(ms: number, now = Date.now()): string {
  const d = new Date(ms);
  const mins = Math.round((now - ms) / 60_000);
  const ago = mins < 1 ? "just now" : mins < 60 ? `${mins} min ago`
    : mins < 48 * 60 ? `${Math.round(mins / 60)} h ago` : `${Math.round(mins / 1440)} days ago`;
  const clock = d.toLocaleString(undefined, { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  return `${clock} (${ago})`;
}

/** Above every page (Layout). Offline: the yellow warning, with how old the
 *  data on screen is, and Retry. Online but showing old saved data while it
 *  refreshes: a quieter note, gone once fresh data arrives. Never green. */
export function OfflineBanner() {
  const since = useSyncExternalStore(subscribeReach, getOfflineSince, getOfflineSince);
  const oldest = useOldestShown();
  const fetching = useIsFetching() > 0;
  const [checking, setChecking] = useState(false);
  const [, tick] = useState(0);
  useEffect(() => { // keep "N min ago" honest
    const t = setInterval(() => tick((n) => n + 1), 60_000);
    return () => clearInterval(t);
  }, []);

  if (since !== null) {
    const retry = async () => { setChecking(true); await probe(); setChecking(false); };
    return (
      <div role="status" data-testid="offline-banner"
        className="mb-3 flex items-start gap-2 rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-sm text-warn">
        <WifiOff size={18} className="mt-0.5 shrink-0" />
        <div className="min-w-0 flex-1">
          <div className="font-semibold">Offline: the app isn't reachable</div>
          <div className="text-warn/90">
            The Mac running it is asleep or on battery.{" "}
            {oldest > 0 ? <>Showing data saved {when(oldest)}. Nothing can be saved until it's back.</>
              : <>This page has no saved copy yet.</>}
          </div>
        </div>
        <button onClick={retry} disabled={checking}
          className="flex h-9 shrink-0 items-center gap-1 rounded-md border border-warn/40 px-2 text-xs font-semibold disabled:opacity-50">
          <RefreshCw size={14} className={checking ? "animate-spin" : ""} />{checking ? "Checking" : "Retry"}
        </button>
      </div>
    );
  }
  if (fetching && oldest > 0 && Date.now() - oldest > OLD_MS) {
    return (
      <div role="status" data-testid="stale-banner"
        className="mb-3 flex items-center gap-2 rounded-md border border-[#1c83e1]/40 bg-[#1c83e1]/10 px-3 py-2 text-sm text-[#9ecbf5]">
        <RefreshCw size={14} className="shrink-0 animate-spin" />
        <span className="min-w-0">Showing data saved {when(oldest)} while it refreshes.</span>
      </div>
    );
  }
  return null;
}
