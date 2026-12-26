/**
 * The Draft Helper -- Rotowire's season Top 400 as a live draft board, with
 * the transfer-risk discount and FPL's own draft rank beside it. The board
 * comes from draft_helper_service, the module the legacy page renders from.
 *
 * Taken and Mine are the drafter's own marks and never reach the server: they
 * live in this browser (localStorage), keyed `Player|Team|Position` exactly as
 * the legacy page keys its session state.
 */
import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { get, post, type Row, type Table } from "../../lib/api";
import StyledTable from "../../components/StyledTable";
import { Caption, Md, Notice, QueryState, SectionTitle } from "../../components/ui";

interface Board {
  board: Table;
  columns: string[];
  has_risk: boolean;
  help: Record<string, string>;
  message: { kind: "info" | "warning" | "success"; text: string };
  news_error: string | null;
  scan: { cached: number; total: number; missing: number; caption: string };
  arrivals: Table | null;
  arrivals_caption: string;
  positions: string[];
}

const STORE = "fpl.draftHelper.marks";
type Marks = { taken: string[]; mine: string[] };

function useMarks(): [Marks, (m: Marks) => void] {
  const [marks, setMarks] = useState<Marks>(() => {
    try {
      return { taken: [], mine: [], ...JSON.parse(localStorage.getItem(STORE) ?? "{}") };
    } catch {
      return { taken: [], mine: [] };
    }
  });
  useEffect(() => localStorage.setItem(STORE, JSON.stringify(marks)), [marks]);
  return [marks, setMarks];
}

const fmt = {
  "Δ": (v: number) => (v > 0 ? "+" : "") + v.toFixed(0),
  Risk: (v: number) => `${v.toFixed(0)}%`,
};

export default function DraftHelper() {
  const [depth, setDepth] = useState(150);
  const [adjust, setAdjust] = useState(true);
  const [adjustMinutes, setAdjustMinutes] = useState(true);
  const params = `depth=${depth}&adjust=${adjust}&adjust_minutes=${adjustMinutes}`;
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["helper", params], queryFn: () => get<Board>(`/api/draft/helper/board?${params}`) });
  const scan = useMutation({
    mutationFn: () => post<Board>(`/api/draft/helper/scan?${params}`, {}),
    onSuccess: (data) => qc.setQueryData(["helper", params], data),
  });

  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <div className="rounded-xl bg-gradient-to-br from-[#37003c] to-[#5a0060] px-5 py-4">
        <h1 className="text-2xl font-bold text-accent">🧠 Draft Helper — Season Rankings</h1>
        <p className="text-sm text-white/80">
          Mark draftees as <strong>Taken</strong> or <strong>Mine</strong> to keep your live board clean during the draft.
        </p>
      </div>

      <SectionTitle>🚨 Transfer Risk</SectionTitle>
      <div className="flex flex-wrap items-start gap-6 text-sm">
        <div className="space-y-1">
          <label className="flex items-center gap-2" title="Discount each player's season projection by how likely he is to leave the Premier League, and how much of the season that would cost.">
            <input type="checkbox" checked={adjust} onChange={(e) => setAdjust(e.target.checked)} /> Adjust for transfer risk
          </label>
          <label className="flex items-center gap-2" title="Discount players whose club is signing someone in their position. Capped at 25%, so it separates similar players rather than overriding quality.">
            <input type="checkbox" checked={adjustMinutes} onChange={(e) => setAdjustMinutes(e.target.checked)} /> Adjust for incoming signings
          </label>
        </div>
        <label className="flex flex-col gap-1" title="How far down the board to check for transfer news.">
          <span className="text-xs text-muted">Scan depth</span>
          <input type="number" min={25} max={400} step={25} value={depth}
            onChange={(e) => setDepth(Math.min(400, Math.max(25, Number(e.target.value) || 150)))}
            className="w-24 rounded border border-border bg-panel px-2 py-1" />
        </label>
        <div className="space-y-1">
          <button onClick={() => scan.mutate()} disabled={scan.isPending}
            className="rounded-md border border-border px-3 py-1.5 hover:bg-panel disabled:opacity-50">
            {scan.isPending ? "Checking transfer news…" : "🔍 Scan transfer news"}
          </button>
          {q.data && <Caption>{q.data.scan.caption}</Caption>}
        </div>
      </div>
      {scan.isError && <Notice kind="warning" text={(scan.error as Error).message} />}

      <QueryState q={q} loading="Loading the season rankings…">{(b) => <BoardView b={b} />}</QueryState>
    </div>
  );
}

function BoardView({ b }: { b: Board }) {
  const [marks, setMarks] = useMarks();
  const [search, setSearch] = useState("");
  const [positions, setPositions] = useState<string[]>([]);
  const [onlyAvailable, setOnlyAvailable] = useState(true);
  const taken = useMemo(() => new Set(marks.taken), [marks.taken]);
  const mine = useMemo(() => new Set(marks.mine), [marks.mine]);

  const toggle = (which: "taken" | "mine", key: string) => {
    const set = new Set(marks[which]);
    if (set.has(key)) set.delete(key);
    else set.add(key);
    setMarks({ ...marks, [which]: [...set] });
  };

  const rows = useMemo(() => {
    const needle = search.trim().toLowerCase();
    return b.board.rows
      .map((r): Row => ({ ...r, _key: String(r.key), Taken: taken.has(String(r.key)), Mine: mine.has(String(r.key)) }))
      .filter((r) => !needle || String(r.Player ?? "").toLowerCase().includes(needle))
      .filter((r) => !positions.length || positions.includes(String(r.Position)))
      .filter((r) => !onlyAvailable || !r.Taken);
  }, [b.board.rows, search, positions, onlyAvailable, taken, mine]);

  const table: Table = { columns: [...b.columns, "Taken", "Mine", "_key"], rows };
  const box = (which: "taken" | "mine") => (v: unknown, row: Row) => (
    <input type="checkbox" checked={Boolean(v)} onChange={() => toggle(which, String(row._key))} />
  );
  // Counted over this board only, as the service's summary does: a mark left
  // over from an earlier board is not a player on this one.
  const onBoard = new Set(b.board.rows.map((r) => String(r.key)));
  const takenHere = marks.taken.filter((k) => onBoard.has(k)).length;
  const picks = b.board.rows.filter((r) => mine.has(String(r.key)))
    .sort((x, y) => Number(x.Rank ?? 1e9) - Number(y.Rank ?? 1e9));

  return (
    <>
      {b.news_error && <Notice kind="warning" text={`Transfer news unavailable (${b.news_error}). Rankings shown undiscounted.`} />}
      {b.arrivals && (
        <details className="rounded-lg border border-border px-3 py-2 text-sm">
          <summary className="cursor-pointer font-semibold">🛬 Incoming signings ({b.arrivals.rows.length})</summary>
          <Caption>{b.arrivals_caption}</Caption>
          <StyledTable table={b.arrivals} opts={{ maxHeight: 400, left: ["Headline", "Club"] }} />
        </details>
      )}
      <Notice kind={b.message.kind} text={b.message.text} />

      <div className="flex flex-wrap items-end gap-5 text-sm">
        <label className="flex flex-col gap-1">
          <span className="text-xs text-muted">Search player</span>
          <input value={search} onChange={(e) => setSearch(e.target.value)} className="w-64 rounded border border-border bg-panel px-2 py-1" />
        </label>
        <div className="flex items-center gap-1">
          <span className="mr-1 text-xs text-muted">Filter positions</span>
          {b.positions.map((p) => (
            <button key={p} onClick={() => setPositions(positions.includes(p) ? positions.filter((x) => x !== p) : [...positions, p])}
              className={`rounded border px-2 py-0.5 text-xs ${positions.includes(p) ? "border-accent-alt text-accent-alt" : "border-border text-muted"}`}>{p}</button>
          ))}
        </div>
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={onlyAvailable} onChange={(e) => setOnlyAvailable(e.target.checked)} /> Show only available
        </label>
        <button onClick={() => setMarks({ taken: [], mine: [] })} className="rounded-md border border-border px-3 py-1 hover:bg-panel">Reset Board</button>
      </div>

      <SectionTitle>📋 Rankings</SectionTitle>
      <Caption><Md text="Tip: Uncheck **Show only available** if you need to mark players as taken. Marks save in this browser as you tick them." /></Caption>
      <StyledTable table={table} opts={{ maxHeight: 640, format: fmt, left: ["Transfer Note"], keyColumns: ["Player", "Adj Points", "Taken", "Mine"], cell: { Taken: box("taken"), Mine: box("mine") } }} />
      <details className="text-sm text-muted">
        <summary className="cursor-pointer">Column guide</summary>
        <ul className="mt-1 list-disc space-y-1 pl-5">
          {b.columns.filter((c) => b.help[c]).map((c) => <li key={c}><strong className="text-text">{c}</strong> — {b.help[c]}</li>)}
        </ul>
      </details>

      <details className="rounded-lg border border-border px-3 py-2 text-sm">
        <summary className="cursor-pointer font-semibold">📋 My Picks (selected as Mine)</summary>
        {picks.length ? (
          <StyledTable table={{ columns: ["Rank", "Player", "Team", "Position"], rows: picks }} />
        ) : <Caption>Tick Mine beside a player to add him here.</Caption>}
      </details>
      <div className="rounded-lg border border-border bg-[#1a1a2e] px-4 py-3 text-sm">
        <span className="font-bold text-accent">{b.board.rows.length - takenHere}</span> Available •{" "}
        <span className="font-bold text-accent">{takenHere}</span> Taken •{" "}
        <span className="font-bold text-accent">{b.board.rows.length}</span> Total
      </div>
    </>
  );
}
