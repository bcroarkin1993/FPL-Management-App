/**
 * Every source scored after the fact -- the measurement behind the blend's
 * weights. Deliberately cautious: below the confidence threshold it warns
 * rather than presenting a table built on too little history as a verdict.
 */
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get, type Table } from "../../lib/api";
import StyledTable, { pyFormats } from "../../components/StyledTable";
import { Caption, Md, Notice, QueryState, SectionTitle } from "../../components/ui";

type Skill = { kind: "better" | "worse" | "level"; pct: number; baseline: string } | null;
interface Verdict {
  question: string; metric: string; fmt: string; best_label: string | null; contenders: string[];
  skill: Skill; value: number | null; best: string | null; note: string | null;
  leads_in: number; gameweeks: number; n: number;
}
type Report =
  | { empty: true; note: string; pre: number[]; actuals: number[] }
  | {
      empty: false; note: string; confident: boolean; backfilled: number[];
      verdicts: Verdict[];
      head_to_head: { label: string; table: Table }[];
      glossary: { table: Table; baselines: string[] };
      error_by_source: Table | null;
      end_to_end: { mae: number; bias: number; spearman: number } | null;
      start_model: { by_source: Table | null; calibration: Table | null; cohorts: Table | null } | null;
      per_gameweek: Table;
      horizon_length: { best_weeks: number; note: string; n: number; table: Table; decay: Table | null; overlap: Table | null; thin: string | null } | null;
      weights: {
        fitted: boolean; note: string | null; current_text: string | null; table: Table | null;
        gameweeks: number | null; n: number | null; mae: number | null; current_mae: number | null;
        band_size: number | null; tie_band_pct: number; configured_in_band: boolean | null;
        recommended_changed: boolean | null; recommended_text: string | null; min_gameweeks: number; marginals: Table | null;
      };
    };

const gwList = (gws: number[]) =>
  !gws.length ? "none" : gws.length === 1 ? `GW${gws[0]}` : gws.slice(0, -1).map((g) => `GW${g}`).join(", ") + ` and GW${gws[gws.length - 1]}`;
const join = (xs: string[]) => (xs.length <= 1 ? (xs[0] ?? "") : xs.slice(0, -1).join(", ") + " and " + xs[xs.length - 1]);
const fmtPy = (spec: string, v: number) => pyFormats({ x: spec }).x!(v);

export default function AccuracyView() {
  const q = useQuery({ queryKey: ["hub", "accuracy"], queryFn: () => get<Report>("/api/projections/accuracy"), staleTime: 600_000 });
  return <QueryState q={q} loading="Scoring every archived gameweek…">{(r) => <Body r={r} />}</QueryState>;
}

function Body({ r }: { r: Report }) {
  if (r.empty)
    return (
      <>
        <Notice kind="info" text={r.note} />
        <Caption>
          Snapshots held: projections for {gwList(r.pre)}, actual points for {gwList(r.actuals)}. Both halves are needed before a gameweek can be scored.
        </Caption>
      </>
    );
  return (
    <div className="space-y-6">
      {r.confident ? <Caption>{r.note}</Caption> : <Notice kind="warning" text={r.note} />}
      {!!r.backfilled.length && (
        <Caption>
          ⚠️ {gwList(r.backfilled)} captured after the deadline. A backfill can see team news — in the limit, lineups — that no manager had when they picked,
          so it flatters every source in it. Shown here, but never used to fit blend weights.
        </Caption>
      )}
      <Verdicts r={r} />
      <Glossary g={r.glossary} />

      <section>
        <SectionTitle>Error by source</SectionTitle>
        <Caption>
          <Md text="**Starters** compares each source's *if he starts* projection against what players who actually started scored — it isolates the points model from the minutes model. Every source is scored on the same players. **MAE** is the average miss in points; **bias** is signed, so a source that is consistently high reads positive." />
        </Caption>
        {r.error_by_source && (
          <>
            <StyledTable
              table={r.error_by_source}
              opts={{ negative: ["MAE", "RMSE"], left: ["Source"], sortable: false, format: pyFormats({ Coverage: "{:.0f}%", MAE: "{:.2f}", RMSE: "{:.2f}", Bias: "{:+.2f}", "Rank corr": "{:.2f}" }) }}
            />
            <Caption>Coverage is the share of the player pool each source priced at all — a real property of the source, not a flaw. Rotowire's low number is it listing only expected starters.</Caption>
          </>
        )}
      </section>

      {r.end_to_end && (
        <section>
          <SectionTitle>End-to-end</SectionTitle>
          <Caption>
            <Md text="The blended **expected points** against actual points across every player, including those who never played and scored zero. This is the number the app is actually judged on." />
          </Caption>
          <div className="mt-2 grid grid-cols-3 gap-3">
            {[
              ["MAE", r.end_to_end.mae.toFixed(2)],
              ["Bias", fmtPy("{:+.2f}", r.end_to_end.bias)],
              ["Rank correlation", r.end_to_end.spearman.toFixed(2)],
            ].map(([k, v]) => (
              <div key={k} className="card">
                <div className="eyebrow">{k}</div>
                <div className="text-2xl font-bold">{v}</div>
              </div>
            ))}
          </div>
        </section>
      )}

      {r.start_model && <StartModel sm={r.start_model} />}

      <Collapsible title="Per gameweek">
        <StyledTable table={r.per_gameweek} opts={{ left: ["Source", "Scope", "Capture"], format: pyFormats({ MAE: "{:.2f}", Bias: "{:+.2f}", "Rank corr": "{:.2f}" }) }} />
      </Collapsible>

      <HorizonLength h={r.horizon_length} />
      <Weights w={r.weights} />
    </div>
  );
}

function Collapsible({ title, children }: { title: string; children: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-lg border border-border">
      <button onClick={() => setOpen((o) => !o)} className="w-full px-3 py-2 text-left text-sm font-semibold">
        {open ? "▾" : "▸"} {title}
      </button>
      {open && <div className="space-y-2 px-3 pb-3">{children}</div>}
    </div>
  );
}

function SkillLine({ s }: { s: Skill }) {
  if (!s) return null;
  if (s.kind === "better") return <span><b>{s.pct.toFixed(0)}%</b> of the way from <i>{s.baseline}</i> to perfect</span>;
  if (s.kind === "worse") return <span><b>{s.pct.toFixed(0)}% worse</b> than simply <i>{s.baseline}</i> — the ordering is what separates the sources</span>;
  return <span><b>level with</b> simply <i>{s.baseline}</i></span>;
}

function Verdicts({ r }: { r: Extract<Report, { empty: false }> }) {
  if (!r.verdicts.some((v) => v.best)) return null;
  return (
    <section>
      <SectionTitle>The short version</SectionTitle>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {r.verdicts.map((v) =>
          !v.best ? (
            <Notice key={v.question} kind="info" text={v.note || "Not scoreable yet."} />
          ) : (
            <div key={v.question} className="rounded-xl border border-[#2a2f52] bg-panel-2 px-4 py-3.5">
              <div className="text-[0.78rem] uppercase tracking-wider text-[#8fa3c8]">{v.question}</div>
              <div className="my-1 text-xl font-bold text-[#7ee787]">{v.best_label}</div>
              <div className="text-[0.9rem]"><SkillLine s={v.skill} /></div>
              <div className="mt-1 text-[0.8rem] text-[#8fa3c8]">
                {v.metric} {v.value != null ? fmtPy(v.fmt, v.value) : ""} · {v.contenders.length ? "level with " + join(v.contenders) : "clear of every other source"}
              </div>
              <div className="mt-1 text-[0.78rem] text-[#8fa3c8]">
                led in {v.leads_in} of {v.gameweeks} gameweek{v.gameweeks === 1 ? "" : "s"} · {v.n.toLocaleString()} scored
              </div>
            </div>
          ),
        )}
      </div>
      <Caption>
        <Md text='Decided by comparing sources **in pairs, on the players both of them priced**, and **per player** within a pair, which is what lets so few gameweeks separate anything. "Level with" means the 95% interval on that difference still contains zero.' />
      </Caption>
      <Caption>
        <Md text='⚠️ The interval is across *players*, not across *gameweeks*. A source that happened to read these particular weeks well looks exactly like a better source, which is what the "led in N of M" line is there to temper.' />
      </Caption>
      <Collapsible title="Head to head">
        {r.head_to_head.map((h) => (
          <div key={h.label}>
            <div className="mb-1 font-semibold">{h.label}</div>
            <StyledTable table={h.table} opts={{ sortable: false, left: ["Matchup", "Better"], format: { By: (v) => v.toFixed(3) } }} />
          </div>
        ))}
      </Collapsible>
    </section>
  );
}

function Glossary({ g }: { g: { table: Table; baselines: string[] } }) {
  return (
    <Collapsible title="What do these numbers mean?">
      <StyledTable table={g.table} opts={{ sortable: false, left: ["Metric", "Good is", "What it measures"] }} />
      <Caption>
        <Md text="**A score needs something to be compared against.** The baseline is the dumbest forecast that still respects the data — one number for everybody:" />
      </Caption>
      {g.baselines.map((b) => (
        <Caption key={b}><Md text={b} /></Caption>
      ))}
      <Caption>
        <Md text="**Reading the colours.** Every table shades its numbers on one red-to-green scale, fixed to the whole population being shown, never re-derived from the rows left after a filter." />
      </Caption>
    </Collapsible>
  );
}

function StartModel({ sm }: { sm: NonNullable<Extract<Report, { empty: false }>["start_model"]> }) {
  return (
    <section>
      <SectionTitle>Will he start?</SectionTitle>
      <Caption>
        <Md text="The minutes model on its own, scored against whether each player actually started. **Brier** is the average squared miss on a probability, so it rewards being right *and* appropriately unsure. **AUC** is ordering alone, where 0.5 is a coin flip. **Bias** is here because a source can order perfectly and still state every probability far too high." />
      </Caption>
      {sm.by_source && (
        <StyledTable
          table={sm.by_source}
          opts={{ negative: ["Brier"], positive: ["AUC"], left: ["Source"], sortable: false, format: pyFormats({ Coverage: "{:.0f}%", Brier: "{:.3f}", Bias: "{:+.3f}", AUC: "{:.3f}" }) }}
        />
      )}
      {sm.calibration && (
        <>
          <div className="mt-3 font-semibold">Calibration</div>
          <Caption>Whether a stated probability means what it says — the table a single score cannot show you.</Caption>
          <StyledTable table={sm.calibration} opts={{ sortable: false, format: pyFormats({ Predicted: "{:.0f}%", "Actually started": "{:.0f}%", Gap: "{:+.0f}" }) }} />
        </>
      )}
      {sm.cohorts && (
        <Collapsible title="What Rotowire's silence is worth">
          <Caption>
            <Md text="Rotowire lists about eleven players a club, so it *omitting* someone is a lineup call. These cells are what the engine's two tunable constants act on; each is retuned on its own sample. Backfills are excluded." />
          </Caption>
          <StyledTable table={sm.cohorts} opts={{ sortable: false, format: pyFormats({ Predicted: "{:.1f}%", Started: "{:.1f}%", Constant: "{:.0f}%" }) }} />
        </Collapsible>
      )}
    </section>
  );
}

function HorizonLength({ h }: { h: Extract<Report, { empty: false }>["horizon_length"] }) {
  return (
    <section>
      <SectionTitle>How far ahead is worth projecting?</SectionTitle>
      {!h ? (
        <Notice kind="info" text="No archived FFP gameweek has a complete run of actual points after it yet, so horizon length cannot be scored." />
      ) : (
        <>
          <div className="rounded-xl border border-[#2a2f52] bg-panel-2 px-4 py-3.5">
            <div className="text-[0.78rem] uppercase tracking-wider text-[#8fa3c8]">Best window</div>
            <div className="my-1 text-xl font-bold text-[#7ee787]">{h.best_weeks} gameweek{h.best_weeks === 1 ? "" : "s"}</div>
            <div className="text-[0.85rem] text-[#c8d2e4]"><Md text={h.note} /></div>
          </div>
          <Caption>
            <Md text="**ROS weights a 3-gameweek total at 40%**, so this asks whether that window is the right length. Rank correlation, because the scoring model percentiles this term: the ordering is what matters." />
          </Caption>
          <StyledTable
            table={h.table}
            opts={{ positive: h.table.columns.filter((c) => c !== "Window"), left: ["Window"], sortable: false, format: Object.fromEntries(h.table.columns.filter((c) => c !== "Window").map((c) => [c, (v: number) => v.toFixed(3)])) }}
          />
          <Caption>Column headings are the anchor gameweek and how many weeks of actual points it was scored over. n={h.n} players per cell.</Caption>
          {h.decay && (
            <>
              <div className="mt-3 font-semibold">Why: a forecast decays fast</div>
              <StyledTable table={h.decay} opts={{ positive: ["Rank corr"], negative: ["Weeks early"], sortable: false, format: { "Rank corr": (v) => v.toFixed(3) } }} />
            </>
          )}
          {h.overlap && (
            <>
              <div className="mt-3 font-semibold">Why: a long window is mostly player quality</div>
              <StyledTable table={h.overlap} opts={{ positive: ["vs season points", "vs the 3GW window"], sortable: false, format: { "vs season points": (v) => v.toFixed(3), "vs the 3GW window": (v) => v.toFixed(3) } }} />
            </>
          )}
          {h.thin && <div className="mt-2"><Notice kind="warning" text={h.thin} /></div>}
        </>
      )}
    </section>
  );
}

function Weights({ w }: { w: Extract<Report, { empty: false }>["weights"] }) {
  return (
    <section>
      <SectionTitle>Blend weights</SectionTitle>
      {!w.fitted ? (
        <>
          <Notice kind="info" text={w.note ?? ""} />
          <Caption>Current weights: {w.current_text}</Caption>
        </>
      ) : (
        <div className="space-y-2">
          <Caption>Fitted on {w.gameweeks} gameweek{w.gameweeks === 1 ? "" : "s"} ({w.n} player-gameweeks), pre-deadline captures only.</Caption>
          {w.table && <StyledTable table={w.table} opts={{ sortable: false, left: ["Source"], format: pyFormats({ Current: "{:.0f}%", "Best fit": "{:.0f}%", Recommended: "{:.0f}%" }) }} />}
          <Caption>
            <Md text={`Current weights give MAE **${w.current_mae!.toFixed(3)}**; the best fit gives **${w.mae!.toFixed(3)}** (${(w.current_mae! - w.mae!).toFixed(3)} better).`} />
          </Caption>
          {(w.band_size ?? 0) > 1 && (
            <Caption>
              <Md text={`**${w.band_size} weightings are within ${w.tie_band_pct.toFixed(1)}% of that best fit**, so this sample cannot choose between them. *Recommended* is the smallest change that reaches the band.`} />
            </Caption>
          )}
          {w.configured_in_band ? (
            <Notice kind="success" text="The configured weights are already inside the band — there is no change this history supports making." />
          ) : w.recommended_changed ? (
            <Notice kind="info" text={`Configured weights sit outside the band. The smallest supported change is ${w.recommended_text}.`} />
          ) : null}
          {(w.gameweeks ?? 0) < w.min_gameweeks && (
            <Notice kind="warning" text={`This fit is on ${w.gameweeks} gameweeks. The configured weights are deliberately left alone until there are at least ${w.min_gameweeks}.`} />
          )}
          {w.marginals && (
            <>
              <div className="mt-3 font-semibold">Would adding an unused source help?</div>
              <StyledTable table={w.marginals} opts={{ sortable: false, left: ["Source", "Verdict"], format: pyFormats({ "At weight": "{:.0f}%", "MAE change": "{:+.3f}" }) }} />
              <Caption>
                <Md text="A negative *MAE change* would mean the blend got more accurate. **No evidence** means the interval still contains zero, or it helped in half the gameweeks or fewer — so its weight stays 0." />
              </Caption>
            </>
          )}
        </div>
      )}
    </section>
  );
}
