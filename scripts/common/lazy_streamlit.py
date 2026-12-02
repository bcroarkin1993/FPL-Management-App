"""`st`, imported only when a render function actually touches it.

Two kinds of shared module still render:

- **Computation plus a legacy render helper or two**:
  `bench_analysis.render_bench_analysis`,
  `fixture_helpers.render_key_differentials`, `scraping.render_ffp_status`,
  `luck_analysis.render_*`, `error_helpers.show_api_error`.
- **Render modules with pure helpers worth keeping**: `styled_tables` (its
  `value_rgb` colour ramp is what the React tables port), `season_odds`,
  `team_analysis_helpers`, `week_render`.

A module-level `import streamlit` in any of them made every computation that
imports it depend on Streamlit. `styled_tables` alone dragged in `utils` and,
through it, `player_pool`, and the FastAPI layer must not depend on that.

`from scripts.common.lazy_streamlit import st` keeps those helpers working
unchanged. The name stays `st`, so `patch("<module>.st")` in the tests still
replaces it, and an attribute is resolved at call time, so the suite's
`mock_streamlit` patches on `streamlit.*` still apply. The render helpers go
with the legacy app at cutover; until then this is the seam that keeps their
modules importable without Streamlit.
"""

from __future__ import annotations


class _LazyStreamlit:
    # No `__slots__`: `patch("<module>.st.markdown")` sets an attribute on this
    # object, which then shadows the lazy lookup until the patch is undone.

    def __getattr__(self, name):
        import streamlit
        return getattr(streamlit, name)

    def __repr__(self) -> str:
        return "<lazy streamlit>"


st = _LazyStreamlit()
