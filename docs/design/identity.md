# Player identity, matching and display names

_Moved verbatim from CLAUDE.md on 2026-12-11. The rules distilled from it are in CLAUDE.md under "Rules that bite"._

### Player Matching

Players are matched across sources using a two-step approach:
1. **Canonical normalization** via `canonical_normalize()` strips accents and normalizes names (e.g., "Raúl Jiménez Rodríguez" → "raul jimenez rodriguez")
2. **Team-prioritized fuzzy matching** tries same-team matches first, then falls back to cross-team matching

Key modules:
- `scripts/common/player_matching.py` - `canonical_normalize()`, `PlayerRegistry` class for centralized lookups, `ReferenceMatcher` for tiered source matching
- `scripts/common/utils.py` - `merge_fpl_players_and_projections()` with 80% threshold (60% if team+position match)

**`ReferenceMatcher` — the shared tiered matcher.** Projection sources publish
common names ("Bruno Fernandes"); the FPL bootstrap publishes full legal names
("Bruno Borges Fernandes"). A strict `(name, team)` key misses ~16% of a 425-row
table, and the misses are *silent* — the caller sees NaN, substitutes a neutral
default, and the #2 asset in the game renders as exactly average.

Tiers, loosest last: (1) exact `(name, team)`, (2) exact `(web_name, team)`,
(3) last word, (4) token subset either direction — token sets are unordered so
this also covers reversed names like "Mitoma Kaoru", (5) difflib ≥ 0.78,
(6) exact full name + position with **team ignored**, opt-in per caller.

Three rules exist because breaking them caused real bugs:
- **Every tier below the first two is scoped to Position, and every tier below
  the first two except tier 6 is scoped to Team as well.** A surname-only,
  team-agnostic match once gave Alex Palmer (backup GK) Cole Palmer's (elite MID)
  stats and ranked him top 10.
- **The fuzzy tier requires a shared complete token.** Character similarity
  alone matched "Harrison" to team-mate "Harry Wilson" at 0.79.
- **Tier 6 demands the *whole* name, and only from the full-name query.** It
  exists because two sources disagree about a club for weeks after a transfer —
  FPL had Nicolas Jackson at Villa while FFP still had him at Chelsea — and every
  team-scoped tier misses him. Retrying it on a short `Web_Name` gives the tier
  a one-word key with the team dropped too, which matched Spurs' "Sávio" to a Man
  City row on nothing but the word; pass `cross_team=False` on that retry.

Ambiguity (>1 candidate at a tier) resolves to *no match*. `match_with_tier()`
returns the tier rank so callers can resolve two players contending for one
reference row in favour of the stronger tier — without that, a fuzzy guess can
steal a row an exact match already earned. Two players tying at tier 6 for one
row cancel out rather than one winning a coin flip.

`_claim_reference_rows()` (`analytics.py`) is that whole protocol in one place —
build the matcher, query on `Player` then `Web_Name`, resolve contention by tier
— and all three projection merges go through it.

**Team labels are part of matching.** Every source spells clubs its own way, and
an unmapped label is not cosmetic: matching is scoped by team, so FFP's "Notts
Forest" (absent from `TEAM_FULL_TO_SHORT` until 2026-09-03) sent all 28 Forest
rows past the exact tiers into the loose ones. `tests/live/` now fails on an FFP
label that does not resolve, as well as on a missing current club.

**Matching is now a *boundary* concern, not a per-page one.** A name is resolved
to a player once, where the source is fetched, and every join downstream uses
the resulting id. See "Player identity — one join key, resolved once at the
boundary" below for the rules, the two id spaces, and what is forbidden.

### Player identity — one join key, resolved once at the boundary

`scripts/common/element_ids.py` (the bridge and the constants),
`scraping._attach_projection_ids()` (the Rotowire boundary),
`data_validation.check_player_identity()` (the tripwire),
`tests/common/test_player_identity_wiring.py` (the guard).

**`Player_Code` is the only key a cross-source join may use. `Player_ID` is a
Classic-space scalar for talking to the FPL API — never a join key between two
frames of different provenance.**

**The two FPL APIs do not agree about element ids.** Measured live 2026-10-30,
both publish the same 669 players and **64 of them (9.6%) are numbered
differently**. Every one of those collisions lands on a *real but wrong* player
— never on a missing row — so nothing raises and every value on the row stays
plausible. Draft id 566 is Horníček; read as Classic it is Silva. The
divergence is confined to ids ≥ 554, i.e. players registered after the season
began, which is why it never fires on an established player and always fires on
the in-season-signing cohort the Waiver Wire exists to surface.

`code` is FPL's permanent per-player identifier and agrees on **669 of 669**.
The reason to key on it is not only that it agrees:

| | range |
|---|---|
| `code` | 17761 – 700308 |
| element id | 1 – 669 |

**They are disjoint.** So a code used where an element id is expected — or the
reverse — resolves to *nothing*, which is a visible empty join, where a Draft
id used as a Classic id resolves to the wrong player. One failure you can see;
the other has now cost this app five separate surfaces.
`tests/live/test_element_id_spaces.py` pins the separation, because the whole
argument rests on it, and `check_player_identity()` is blind without it.

**`code_maps()` is the single cached bridge**, returning all four directions
(`draft_id_to_code`, `code_to_classic_id`, `classic_id_to_code`,
`code_to_draft_id`). `draft_to_classic_ids()` derives from it, so the two
bootstraps are fetched once an hour rather than once per consumer.

**Ten crossings, not four.** Four were patched in the commits that discovered
the problem; six more were live, and one was user-visible:
`get_fpl_availability_df` built the availability frame from the **Draft**
bootstrap while three pages joined that frame's `Player_ID` against the
Classic one. Every field it reads is published identically by both APIs, so
nothing looked wrong — only `id` differs. Ten of the affected players carry FPL
news, so **Availability and Injuries were attributing ten injuries to the wrong
player** (Tzolis's hamstring rendered as Van Oevelen's).
`check_element_id_names` on that frame: 64 errors before, 0 after.

The fix at `_get_draft_gw_data` is the shape to copy: it no longer *takes* the
Classic bootstrap. **A space cannot be crossed by code that cannot reach the
other space** — prefer removing the wrong-space object from scope over guarding
its use.

#### Resolution happens once, at the fetch boundary

**Rotowire publishes names and nothing else**, and for a year every consumer
resolved those names itself — the projection engine via `_resolve_ids`,
`attach_weekly_projections` at five page callsites and `merge_season_projections`
at eleven more. Three independent code paths over the same 220 rows, each able
to reach a different answer.

`scraping._attach_projection_ids()` now resolves them once inside the cached
`get_rotowire_player_projections`, so all six consumers share one resolution
and the engine finds `Player_ID` already present. It calls
`projection_engine.resolve_player_ids` — the existing `_resolve_ids` body, made
public and frame-based — so this is a *relocation*, not a fourth matcher.
Measured live: **219 of 220 rows, zero id/name disagreements, 1.93s cold**
inside a 3600s cache. The one miss was "Chema", the Brighton nickname absent
from the FPL name; `name_matching.NICKNAME_ALIASES` now maps it (220 of 220).

**Identity must survive every coercion, and twice it did not.**
`merge_fpl_players_and_projections` took *all* a matched row's fields from the
projection source, discarding the caller's id; `carry_cols=['Player_ID']` was
the workaround and **four of six callsites used it while two forgot** — the two
that run pre-deadline. `_prepare_proj_for_merge` then returned exactly the six
columns the merge wants, discarding the ids the boundary had just resolved.
Both now carry `_IDENTITY_COLS` unconditionally, inside the function, for the
same reason locked-player filtering lives inside
`_compute_transfer_suggestions`: no caller can forget.

#### What it found: two owned players offered as waiver targets

The ownership anti-join was a three-step name chain — `league_ownership`
publishes a name, matched to the FPL stats frame for Team/Position, then fuzzy
matched to Rotowire — and a miss anywhere leaves an owned player in the
available pool. Measured on the live league at GW9 it lost two of 125:

| Player | FPL spelling | Rotowire | Owner | Proj |
|---|---|---|---|---|
| Oliver McBurnie | `Oli McBurnie` | `Oliver McBurnie` | **this manager** | 5.13 |
| Đorđe Petrović | `Đorđe Petrović` | `Djordje Petrovic` | another | 3.41 |

McBurnie sat on the user's own roster, projected 5.13, and ranked as a target
worth claiming. `element-status` knows ownership by element id and needs no
names, and `get_fpl_player_mapping` carries each element's code, so
`_codes_in_state()` crosses from the Draft space to the join key with neither
name matching nor the id-translation step.

**It is unioned into the anti-join, never substituted for it.** A code that
fails to resolve can then only fail to *remove* someone — it cannot re-admit a
player the names correctly removed. The same union is applied to the locked
flag, where the two paths already agree exactly, so that half is robustness
rather than a fix.

#### The guard, and what is deliberately still allowed

`tests/common/test_player_identity_wiring.py` asserts that fuzzy scoring has
one home (`player_matching`, the last fuzzy matcher and on its way out rather
than endorsed), that `ReferenceMatcher` is built only in the five boundary
modules, and that identity survives the three places that used to drop it. The
allowlists are commented per entry, so adding a sixth resolver is a reviewed
act rather than an accident.

**Nine sources publish no identifier of any kind** — Rotowire's weekly and
season tables and projected XIs, Sportsgambler, the FFP spreadsheet fallback,
`archive/ffp/GW03.json`, premierleague.com's injuries, the odds index, and
transfer-news prose. A name match is irreducible for those; it just happens
once, at fetch, and produces a code.

Deleted, all name-keyed joins that were loaded rather than live:
`_backfill_player_ids` (`fuzz.WRatio` ≥ 85 falling through to **league-wide,
position-agnostic** scope — the Alex/Cole Palmer shape, and the live roster
measurement showed the name merge resolving 15 of 15 with this filling 0),
`PlayerRegistry` / `get_player_registry` (built from the Draft bootstrap and
stamped its ids as `Player_ID`; no callers, so the first one would have
reintroduced the bug), `attach_availability` (joined `(Player, Team)` *first*
and fell back to the id — the priority inverted), `team_optimizer`, and
`analytics._add_fdr_and_form` (a twin of the waiver_wire function whose drift
had reached calling two functions that do not exist in that module).

**The archive is keyed on the code too.** `projection_snapshot` writes
`player_code` beside `player_id`, which is not cosmetic: element ids are
**reassigned at season rollover**, so a snapshot keyed only on `player_id` can
never be joined to a later season, and accumulated history is the accuracy
harness's whole value.

**Live effect on everything else: none.** The blended pool over all 669 players
is byte-identical across the whole change — `Proj`, `Proj_Start`, `Start_Pct`
and `Proj_Next3` all 0 rows differing, and no rendered name changed. The
refactor moves the *key*, not the numbers; the only intended behaviour change
is the two owned players leaving the available pool (97 → 95).

Two test-infrastructure notes, both of which were the difference between a test
and a green tick. **Fixture elements carry `code`** (`tests/conftest.py`):
without one every producer stamps `<NA>`, every join falls back to names, and
the suite passes having exercised none of the code path — so
`test_build_pool_really_stamps_it` asserts the column is *populated*, not
merely present. And **`classic_id_names` is stubbed offline**: `st.cache_data`
is a pass-through in this suite, so the blend's new cross-check made a real
bootstrap request per call and cost the offline run **+31 seconds**, which is
the regression the lineup-XI stubs already exist to prevent.

### Player Display Names

**Always render player names via `display_names.display_of()`, and resolve them
with `display_names.attach_display_names()`.** `to_display_name()`
(`text_helpers`) is the formatter underneath; call it directly only where you
hold the bootstrap element's three name fields.

`scripts/common/display_names.py` exists because there were **three**
bootstrap->display maps (`waiver_wire._display_name_maps`,
`element_ids.classic_id_names`, `player_pool.build_pool`), **four** copies of the
`Display_Name or Player` fallback, each with a different default and different
NaN handling, and **two** re-derivations that recovered `first`/`second` by
splitting a legal name on whitespace. That last pair is the lossy one: "Igor
Thiago Nascimento Rodrigues" splits to first="Igor", and `to_display_name`
cannot then recover "Igor Thiago", whose surname sits in `first_name`. The wrong
answer it gives is plausible.

Resolution order is **player code, then element id, then a name that identifies
exactly one player**, which is the app's join-key order. The code matters for
the same reason it does everywhere else: it is the only id both FPL APIs agree
on, so a frame carrying one cannot be mislabelled by an id that crossed API
spaces -- which is exactly how a tenth of the pool came to show another player's
name on the Waiver Wire.

**Diacritics are kept.** The common name is the one with its accents in it. The
Waiver Wire stripped them for no reason recorded in the commit that introduced
it, so one page rendered "Odegaard" and "Hornicek" while every other surface
rendered them properly.

Two guards in `tests/common/test_display_names.py`: nothing outside that module
may re-derive the `Display_Name or Player` fallback, and no `to_display_name`
call may be fed from a split string. The second tracks the *variable* a split
was assigned to, because the real bug was two statements -- a detector looking
only inside the call saw nothing, which the self-check caught.

Pages that render a raw `web_name` are a recurring regression: Classic
Transfers, Wildcard, Free Hit and Price Changes all built pools straight from
the bootstrap and rendered `web_name`, so they read "B.Fernandes", "Matheus N."
and "Tóth.A". All four held the real name fields while building the rows.
Verified after the fix: zero of 669 display names contain a dot.

**A selectbox keeps `Player` as its option value and changes only the label**
(`format_func`). Using the display name as the key makes the lookup that follows
-- `squad_df[squad_df["Player"] == selected]` -- ambiguous the moment two players
share a display name.

**A frame indexed by player name uses `resolve_display(row, dmap)`**, which is
the same resolution for one row -- `attach_display_names` needs a name
*column*, which the Draft lineup cards do not have. Those cards previously
rendered the index, which comes from `merge_fpl_players_and_projections`:
Rotowire's common name for a matched row and the FPL legal name for an
unmatched one, so the card read "Bruno Fernandes" or "Rúben dos Santos Gato
Alves Dias" depending only on whether Rotowire had listed him. Live at GW9, 5
of 15 card names change -- four of them restoring diacritics Rotowire strips
("Caoimhín Kelleher", "Enzo Le Fée", "Tarik Muharemović"). The `.player-name`
CSS is `nowrap` with `text-overflow: ellipsis`, so a longer name truncates
rather than wrapping; card heights are computed in Python and the iframe does
not scroll, so wrapping would clip.

Neither raw FPL field is presentable on its own. The bootstrap's full legal name
is what nobody says out loud ("Bruno Borges Fernandes", "Rúben dos Santos Gato
Alves Dias"), and `web_name` is frequently abbreviated or too terse to stand
alone ("B.Fernandes", "A.Becker"). `to_display_name(first_name, second_name,
web_name)` returns the common name — "Bruno Fernandes", "Alisson Becker",
"David Raya", "Matheus Cunha" — handling dotted initials, mononyms
("Gabriel"), and players whose surname sits in the `first_name` field
("Igor Thiago").

Keep the full legal name in a `Player` column for matching, and put the rendered
value in `Display_Name`. **Match on `Player`, display `Display_Name`** — swapping
them silently degrades match rates, since projection sources are matched against
the full name.

**An abbreviation must never be the thing we render.** FPL shortens the
*surname* in `web_name` for a handful of players, which is the mirror image of
the "B.Fernandes" case rule 1 was written for — and rule 1 took the last
dot-segment as a surname without checking it was a word. Five live bootstrap
rows came out wrong:

| first | second | web_name | was | now |
|---|---|---|---|---|
| Matheus | Nunes | `Matheus N.` | Matheus N. | **Matheus Nunes** |
| Bruno | Guimarães Rodriguez Moura | `Bruno G.` | Bruno G. | **Bruno Guimarães** |
| Alex | Tóth | `Tóth.A` | **Alex A** | **Alex Tóth** |
| Junior | Kroupi | `Kroupi.Jr` | **Junior Jr** | **Junior Kroupi** |
| Djiamgone Jocelin Ta | Bi | `Jocelin.T` | Djiamgone Jocelin Ta T | **Jocelin Ta** |

Three of those printed an initial or a generational suffix where a surname
belongs. Reported as *"no results when I search Nunes on the Horizon page"*,
which is the mildest reading of it: a name nobody can search is also a name
nobody can recognise.

Three rules, and the ordering one is the subtle part:

- A dot-segment is only a surname if it is **one of the player's own name
  words**. "A" and "Jr" are not, so they no longer become one.
- A **trailing** initial is expanded from the full name, preferring
  `second_name` and falling back to `first_name` — which is where `Tóth.A`
  finds its "Alex".
- The result is ordered by **legal-name position, not web_name's order**,
  because some of these reverse it: `Tóth.A` is surname-first and must still
  render "Alex Tóth".

Where an abbreviation cannot be expanded, rule 4 now returns the **complete
name** rather than web_name. A full name is always readable and always
searchable; an abbreviation is neither. Verified against the whole live
bootstrap: exactly **5 of 668** display names change and the other 663 are
byte-identical.

**And the search should not depend on the display name being right.**
`player_projections._name_filter()` matches the full legal name alongside the
rendered one and strips accents from both sides — so a surname works even when
FPL has abbreviated it out of the display name, and "Guimaraes" typed on an
ASCII keyboard finds "Guimarães". It backs the search box on all four Hub
tables (Blended, Rotowire, FFP Data, Horizon); the Horizon grid carries the
legal name in a `_search_name` column that is dropped before rendering.

### Waiver Wire names come from the bootstrap, not the frame

Every frame on that page carries whichever name its source publishes — the Draft
roster and FPL stats use the full legal name ("Sávio Moreira de Oliveira"),
projections use Rotowire's — and the cards used to render it raw.
`_attach_display_names()` resolves a `Display_Name` per row through
`to_display_name()`, by element id first and normalized name second, and every
rendered name (cards, roster table, available table) goes through `_display_of()`.
`Player` is untouched: it is what the merges on that page key on.

The name-only fallback keeps a key **only when it resolves to exactly one
player**. A shared surname would otherwise print Cole Palmer's name on Alex
Palmer's card — the display-side version of the match bug in "Player Matching".

