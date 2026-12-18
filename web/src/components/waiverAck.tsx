/**
 * "Claims entered ✓": stops the notifier's Draft waiver reminders for the next
 * waiver round (api/routers/draft.py /waiver-ack, scripts/common/waiver_ack.py).
 *
 * FPL lists pending claims only behind a login the notifier cannot keep, so
 * the reminders cannot see that claims are in: this tells them. Shared by
 * Draft Home and the Waiver Wire.
 */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { del, get, post } from "../lib/api";
import { ACTION_BTN } from "./home";

type AckState =
  | { available: true; gameweek: number; deadline: string; acked: boolean; error: string }
  | { available: false; reason: string };

const KEY = ["draft", "waiver-ack"];

export function WaiverAckButton() {
  const qc = useQueryClient();
  const q = useQuery({ queryKey: KEY, queryFn: () => get<AckState>("/api/draft/waiver-ack"), staleTime: 60_000 });
  const set = useMutation({
    mutationFn: (gameweek: number) => post<AckState>("/api/draft/waiver-ack", { gameweek }),
    onSuccess: (d) => qc.setQueryData(KEY, d),
  });
  const undo = useMutation({
    mutationFn: () => del<AckState>("/api/draft/waiver-ack"),
    onSuccess: (d) => qc.setQueryData(KEY, d),
  });
  const s = q.data;
  if (!s) return null;
  if (!s.available) return <span className="text-xs text-warn">{s.reason}</span>;
  const failure = (set.error ?? undo.error)?.message || s.error;
  const closes = new Date(s.deadline).toLocaleString(undefined, { weekday: "short", hour: "numeric", minute: "2-digit" });
  return (
    <div className="flex flex-wrap items-center gap-2">
      {s.acked ? (
        <>
          <span className="text-sm">✓ GW {s.gameweek} claims marked entered: waiver reminders are off.</span>
          <button className={ACTION_BTN} disabled={undo.isPending} onClick={() => undo.mutate()}>
            Undo
          </button>
        </>
      ) : (
        <button
          className={ACTION_BTN}
          disabled={set.isPending}
          onClick={() => set.mutate(s.gameweek)}
          title={`Stops the Discord waiver reminders for GW ${s.gameweek} (waivers close ${closes}). FPL does not let the notifier see your pending claims, so it cannot tell on its own.`}
        >
          {set.isPending ? "Saving…" : `✓ Claims entered for GW ${s.gameweek}`}
        </button>
      )}
      {failure && <span className="text-xs text-warn">{failure}</span>}
    </div>
  );
}
