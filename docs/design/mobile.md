# Phone layout

The app is laid out by **screen width, not by device**. Below Tailwind's `md`
breakpoint (768px) it uses the phone layout; at `md` and above it uses the
laptop layout, which did not change. A narrow laptop window gets the phone
layout too, which is the point: nothing guesses at the device. Plan and
phases: https://claude.ai/artifact/LK5egHpWJzQqv7SG6uxV6H (Dec 2026).

## Shell (phase 1, `components/Layout.tsx`)

- The laptop sidebar is `hidden md:flex`. On a phone it is replaced by a fixed
  top bar (page title from `pages.pageTitle`, menu button, format), a drawer and
  a bottom tab bar. The sidebar and the drawer render the same `NavPanel`, so
  they cannot list different pages.
- The bottom tabs are **Home · Hub · Fixtures · Waivers/Transfers · Menu**, and
  they follow the current format (`phoneTabs`). The user chose them because they
  open those pages most on a phone. Projected Lineups is in the Menu.
- The bars pad with `env(safe-area-inset-*)` (`.safe-top` / `.safe-bottom`),
  which needs `viewport-fit=cover`. `main` reserves room for both bars.
- Phone inputs are 16px: iOS zooms the page into any smaller input.
- Home-screen app: `public/manifest.json` (standalone, `start_url /fpl`), the
  icons and the Apple meta tags in `index.html`. The live copy serves them as
  root files (`api/app.py` `_mount_web_build`).

## Pages (phases 2–4, 26 Dec 2026)

- **The phone grid rule** (`index.css`): on a phone, every grid and flex child
  in `main` gets `min-width: 0`. Without it a grid track grows to fit a wide
  table, and the page overflows instead of the table scrolling in its box.
  **It lives in `@layer base`.** Unlayered, it outranked every `min-w-*`
  utility (unlayered CSS beats Tailwind's layers regardless of specificity) and
  collapsed the fixed label columns of the My Week list into their text.
- **The rule stops the overflow but can squash.** A three-column grid of cards
  fits 390px only as three slivers. Side-by-side panels are therefore
  `grid-cols-1 md:grid-cols-N`; rows of 4–5 stat tiles go to 2–3 per row; the
  Home pages put League + Team side by side with Your week full width. **The
  check cannot see squashing, only overflow, so look at the screenshots.**
- `StyledTable`: on a phone the first column is sticky (with an opaque
  background, the solid equivalent of the striped rows) and cells are tighter.
- `Segmented` (34 uses): a strip that scrolls sideways when it does not fit.
- `OverviewTable` (the fixtures matchups): one card per match on a phone, since
  seven columns cannot fit.
- `Chart`: on a phone (`usePhone`, the only JS breakpoint) the title is drawn
  as text above the plot, because Plotly cannot wrap it and a long title ran
  off the screen. Height drops to 70% (min 240), margins and type are tighter,
  the legend is horizontal and the modebar is off.
- Checkbox dropdowns anchored to a button are pinned to the screen width on a
  phone.

## Key columns (26 Dec 2026)

A table with `keyColumns` shows only those on a phone, plus the first column
(pinned) and whichever column it is sorted by, with an "All columns" button
above it. Laptop always shows everything. The lists are chosen by hand per
table, aiming at a table that fits 390px without scrolling: a rule ("first five
columns") would hide the number that matters on half the tables. Where two
columns say the same thing, the summary one stays (Hub keeps Proj, not Start %;
Waivers keeps Transfer Score, not ROS; Availability keeps the Status badge, not
Chance to play %). Set on: Hub, Waivers (available, your squad, history), Draft
and Classic H2H standings (`STANDINGS_KEY`), Season Odds, both Team Analysis
squads, Availability, Draft Helper.

- Fewer than two matching columns shows everything (the names have drifted).
- **A name the table lacks fails `./app mobile-check`** (`data-key-missing` on
  the wrapper), so a renamed API column cannot drop silently out of view.
- Some tables cannot fit whatever is kept (transfer history: two full names
  with clubs); they scroll inside their box as before.

Still open from the plan: tap-to-open column help (hover only today).

## Offline (28 Dec 2026)

When the Mac running the live app sleeps, the phone opens on the last data it
loaded, under a yellow Offline banner placed above `<Outlet />` in both layouts
(`components/offline.tsx`). The service worker, the saved cache and the
reachability rules are in `live-app.md`, "Why the phone sometimes can't reach it".

## The check (`./app mobile-check`)

Playwright, dev-only, against an app that is already up (`./app`, or
`FPL_E2E_URL=http://127.0.0.1:8110` for the live copy). It is not part of
`./app check`, which is offline. It opens every nav route at 390px (touch) and
1440px, checks the shell, and saves screenshots to `web/e2e/screenshots/`
(gitignored).

**Overflow is measured against the device width, never `innerWidth`.** A phone
emulation zooms out to fit an overflowing page, as a real phone does, which
widens `innerWidth` until nothing overflows. The first version of the check
passed every page that way while Draft Home was visibly cut off. The check also
counts content clipped by a parent, which `scrollWidth` cannot see. Content
inside a box that scrolls sideways on purpose (a table) is allowed.

`KNOWN_WIDE` lists the pages that still overflow at phone width. It held 14
after phase 1 and was emptied by phases 2–4 on 26 Dec 2026; add a page only
with a reason. A listed page that stops overflowing fails
the check, so the list stays honest.
