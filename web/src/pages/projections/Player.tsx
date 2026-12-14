/**
 * One player's projection, explained: where the number comes from, why he is
 * X% to start, his next six gameweeks and his season so far. Everything is
 * computed in `projections_service.player_detail`; this page only draws it.
 * Each section has its own "not available" state, because an empty panel
 * reads as a bug rather than as "nobody has an opinion about him".
 */
import { Link, useParams } from "react-router";
import { useQuery } from "@tanstack/react-query";
import { get, type PlayerDetail } from "../../lib/api";
import { Caption, Md, Notice, QueryState, SectionTitle } from "../../components/ui";
import { fdrColours } from "../../components/fdr";

const fmt = (v: number | null | undefined, d = 2) => (v == null ? "—" : v.toFixed(d));
const pct = (v: number | null | undefined) => (v == null ? "—" : `${Math.round(v * 100)}%`);

export default function PlayerPage() {
  const { code } = useParams();
  const q = useQuery({ queryKey: ["projections", "player", code], queryFn: () => get<PlayerDetail>(`/api/projections/player/${code}`) });
  return (
    <div className="space-y-5">
      <Link to="/projections" className="text-sm text-accent hover:underline">← Projections Hub</Link>
      <QueryState q={q} loading="Explaining the projection…">
        {(d) => <Detail d={d} />}
      </QueryState>
    </div>
  );
}

function Detail({ d }: { d: PlayerDetail }) {
  const p = d.player;
  return (
    <>
      <header>
        <h1 className="text-2xl font-bold">{p.name}</h1>
        <div className="text-sm text-muted">
          {[p.team, p.pos, p.full_name !== p.name ? p.full_name : null].filter(Boolean).join(" · ")}
        </div>
        {p.news && <Notice kind="warning" text={p.news} />}
      </header>

      <div className="grid grid-cols-3 gap-4">
        <Stat label={`Proj — GW${d.gameweek}`} value={fmt(d.projection.proj)} note="expected points" />
        <Stat label="If he starts" value={fmt(d.projection.proj_start)} note={d.projection.src ?? "no source"} />
        <Stat label="Start %" value={pct(d.projection.start_pct)} note={`Proj = ${fmt(d.projection.proj_start)} × ${pct(d.projection.start_pct)}`} />
      </div>

      <div className="grid grid-cols-2 gap-6">
        <section>
          <SectionTitle>Where the number comes from</SectionTitle>
          <Sources d={d} />
        </section>
        <section>
          <SectionTitle>Why {pct(d.start.pct)} to start</SectionTitle>
          <Start d={d} />
        </section>
      </div>

      <section>
        <SectionTitle>The next six gameweeks</SectionTitle>
        <Run d={d} />
      </section>

      <section>
        <SectionTitle>Season so far</SectionTitle>
        <Season d={d} />
      </section>
    </>
  );
}

function Stat({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="rounded-xl border border-border bg-panel p-4">
      <div className="text-xs uppercase tracking-wide text-muted">{label}</div>
      <div className="text-2xl font-bold text-[#e0e0e0]">{value}</div>
      <div className="text-xs text-muted">{note}</div>
    </div>
  );
}

function Sources({ d }: { d: PlayerDetail }) {
  const priced = d.sources.filter((s) => s.value != null);
  if (!priced.length) return <Caption>No source priced him this gameweek, so there is nothing to blend.</Caption>;
  const max = Math.max(...priced.map((s) => s.value!), d.projection.proj_start ?? 0);
  return (
    <div className="space-y-2">
      {d.sources.map((s) => (
        <div key={s.key}>
          <div className="flex justify-between text-sm">
            <span>{s.label}</span>
            <span className="text-muted">
              {s.value == null ? "not priced" : `${fmt(s.value)} pts · ${s.share == null ? "no weight" : `${Math.round(s.share * 100)}% of the blend`}`}
            </span>
          </div>
          <div className="h-2.5 rounded bg-[#2a2a3e]">
            {s.value != null && <div className="h-2.5 rounded bg-accent" style={{ width: `${(s.value / max) * 100}%`, opacity: s.share ? 1 : 0.4 }} />}
          </div>
        </div>
      ))}
      <Caption>
        <Md text={`Each on the *if he starts* basis. The blend weights them **${d.sources.map((s) => `${s.label.split(" ")[0]} ${Math.round(s.weight * 100)}`).join(" / ")}** across whichever priced him, giving **${fmt(d.projection.proj_start)}**.`} />
      </Caption>
    </div>
  );
}

function Start({ d }: { d: PlayerDetail }) {
  return (
    <div className="space-y-3">
      <ol className="space-y-2">
        {d.start.steps.map((s, i) => (
          <li key={i} className="flex gap-3 text-sm">
            <span className="mt-0.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-[#2a2a3e] text-xs">{i + 1}</span>
            <span><Md text={s.text} /></span>
          </li>
        ))}
      </ol>
      <div className="flex flex-wrap gap-2 text-xs">
        {d.start.xis.map((x) => (
          <span key={x.key} className="rounded-full border border-border px-2.5 py-1">
            {x.label}: <b className={x.vote === "in" ? "text-accent" : x.vote === "out" ? "text-bad" : "text-muted"}>
              {x.vote === "in" ? "starts" : x.vote === "out" ? "left out" : "no opinion"}</b>
          </span>
        ))}
      </div>
      <Caption>
        <Md text="The projected XIs decide who starts only when they agree; where one abstains or they split, the start model stands. FPL's chance of playing is a ceiling, never a source." />
      </Caption>
    </div>
  );
}

function Run({ d }: { d: PlayerDetail }) {
  const weeks = d.run.weeks ?? [];
  if (!d.run.ok || !weeks.length) return <Caption>{d.run.reason ?? "No forecast."}</Caption>;
  const max = Math.max(...weeks.map((w) => w.points ?? 0), 1);
  return (
    <>
      <div className="flex items-end gap-3">
        {weeks.map((w) => (
          <div key={w.gw} className="flex w-24 flex-col items-center gap-1">
            <div className="text-sm font-semibold">{fmt(w.points)}</div>
            <div className="flex h-28 w-full items-end rounded bg-[#1c1a2e]">
              <div className="w-full rounded bg-accent/80" style={{ height: `${((w.points ?? 0) / max) * 100}%` }} />
            </div>
            <div className="text-xs text-muted">GW{w.gw}</div>
            <div className="w-full rounded px-1 py-0.5 text-center text-xs font-semibold"
              style={w.difficulty != null ? fdrColours(w.difficulty) : { background: "#2a2a3e", color: "#9ca3af" }}>
              {w.fixtures.length ? w.fixtures.join(", ") : "blank"}
            </div>
          </div>
        ))}
      </div>
      <Caption>
        <Md text={`Expected points per gameweek. GW${d.gameweek} is the app's own **Proj**; later weeks are Fantasy Football Pundit's forecast. Fixtures are coloured by FFP's difficulty.`} />
      </Caption>
    </>
  );
}

function Season({ d }: { d: PlayerDetail }) {
  const s = d.season;
  if (!s.ok) return <Caption>{s.reason}</Caption>;
  const items: [string, string][] = [
    ["Points", fmt(s.points, 0)], ["Minutes", fmt(s.minutes, 0)], ["Starts", fmt(s.starts, 0)],
    ["Pts / 90", fmt(s.pp90, 1)], ["Form", fmt(s.form, 1)], ["Goals", fmt(s.goals, 0)],
    ["Assists", fmt(s.assists, 0)], ["Clean sheets", fmt(s.clean_sheets, 0)], ["xGI", fmt(s.xgi, 2)],
    ["Price", s.price == null ? "—" : `£${s.price.toFixed(1)}m`], ["Owned", s.owned_pct == null ? "—" : `${s.owned_pct.toFixed(1)}%`],
    ["FPL xP", fmt(s.fpl_xp, 1)],
  ];
  return (
    <div className="grid grid-cols-6 gap-3">
      {items.map(([k, v]) => (
        <div key={k} className="rounded-lg border border-border bg-panel px-3 py-2">
          <div className="text-[0.7em] uppercase tracking-wide text-muted">{k}</div>
          <div className="font-semibold">{v}</div>
        </div>
      ))}
    </div>
  );
}
