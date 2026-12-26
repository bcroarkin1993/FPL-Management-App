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

`KNOWN_WIDE` lists the pages that still overflow at phone width: 14 on
26 Dec 2026. Phases 2–4 empty it. A listed page that stops overflowing fails
the check, so the list stays honest.
