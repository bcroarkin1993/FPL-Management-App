/**
 * The Projections Hub -- what every player is worth this week, and how much
 * to believe it. Grouped by question, not by source. Only the open section is
 * mounted, so only its queries run: the laziness the legacy radio bought.
 */
import { useSearchParams } from "react-router";
import PlayerSearch from "../../components/PlayerSearch";
import { useQueryClient } from "@tanstack/react-query";
import { RefreshCw } from "lucide-react";
import { Segmented } from "../../components/ui";
import BlendedView from "./Blended";
import { FfpView, RotowireView } from "./Sources";
import HorizonView from "./Horizon";
import { CleanSheetsView, GoalsView, MatchesView } from "./Odds";
import AccuracyView from "./Accuracy";

const SECTIONS = ["GW Projections", "Horizon", "Odds", "Accuracy"] as const;
const SUB: Record<string, readonly string[]> = {
  "GW Projections": ["Blended", "Rotowire", "FFP Data"],
  Odds: ["Goal/Assist", "Clean Sheet", "Match Odds"],
};

export default function ProjectionsHub() {
  const [params, setParams] = useSearchParams();
  const qc = useQueryClient();
  const section = (SECTIONS as readonly string[]).includes(params.get("s") ?? "") ? params.get("s")! : SECTIONS[0];
  const subs = SUB[section];
  const sub = subs && subs.includes(params.get("t") ?? "") ? params.get("t")! : subs?.[0];
  const go = (s: string, t?: string) => setParams(t ? { s, t } : { s });

  return (
    <div className="mx-auto max-w-[1400px] space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-3xl font-bold">Projections Hub</h1>
          <p className="text-sm text-muted">What every player is worth this week, and how much to believe it.</p>
        </div>
        <div className="flex items-center gap-2 max-md:w-full">
        <PlayerSearch className="w-72 max-md:w-auto max-md:flex-1" />
        <button
          onClick={() => qc.invalidateQueries({ queryKey: ["hub"] })}
          className="flex items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-sm text-muted hover:text-text"
        >
          <RefreshCw size={14} /> Refresh
        </button>
        </div>
      </div>
      <Segmented options={SECTIONS} value={section as (typeof SECTIONS)[number]} onChange={(s) => go(s)} />
      {subs && (
        <div className="flex gap-1 border-b border-border">
          {subs.map((t) => (
            <button
              key={t}
              onClick={() => go(section, t)}
              className={`-mb-px border-b-2 px-4 py-2 text-sm ${t === sub ? "border-bad text-text" : "border-transparent text-muted hover:text-text"}`}
            >
              {t}
            </button>
          ))}
        </div>
      )}
      {section === "Horizon" ? (
        <HorizonView />
      ) : section === "Accuracy" ? (
        <AccuracyView />
      ) : section === "Odds" ? (
        sub === "Clean Sheet" ? <CleanSheetsView /> : sub === "Match Odds" ? <MatchesView /> : <GoalsView />
      ) : sub === "Rotowire" ? (
        <RotowireView />
      ) : sub === "FFP Data" ? (
        <FfpView />
      ) : (
        <BlendedView />
      )}
    </div>
  );
}
