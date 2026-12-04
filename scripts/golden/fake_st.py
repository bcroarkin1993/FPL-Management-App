"""A stand-in for `streamlit` that records what a page would render.

The golden harness freezes a legacy page by running its renderer against this:
every widget answers with its default (or an override chosen by key or label),
and every table, message, block of markup and chart is recorded in order. When a
page's logic moves into a service, the legacy renderer reads the service -- so
an unchanged recording proves the move left the page as it was.

Deliberately forgiving: any attribute it does not know is a recorder that
returns another FakeSt, so a renderer using some rarely-touched call does not
take the harness down. Only the calls that decide what is drawn are modelled.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


class StopRender(Exception):
    """`st.stop()` -- ends the renderer, as it ends a script run."""


class SessionState(dict):
    """`st.session_state`, which pages read both as a dict and by attribute."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value


class _ColumnConfig:
    """`st.column_config.NumberColumn(...)` and friends: inert descriptions."""

    def __getattr__(self, name):
        return lambda *a, **k: None


class FakeSt:
    column_config = _ColumnConfig()

    def __init__(self, log: Optional[List[tuple]] = None,
                 overrides: Optional[Dict[str, Any]] = None):
        self.log: List[tuple] = [] if log is None else log
        self.overrides: Dict[str, Any] = overrides or {}
        self.session_state: Dict[str, Any] = SessionState()

    # -- recording ----------------------------------------------------------
    def _rec(self, kind, *payload):
        self.log.append((kind,) + payload)

    def _child(self):
        return FakeSt(self.log, self.overrides)

    def _override(self, label, key, default):
        for k in (key, label):
            if k is not None and k in self.overrides:
                return self.overrides[k]
        return default

    # -- text -----------------------------------------------------------------
    def markdown(self, body="", *a, **k):
        self._rec("markdown", str(body))

    def caption(self, body="", *a, **k):
        self._rec("caption", str(body))

    def write(self, *a, **k):
        self._rec("write", " ".join(str(x) for x in a))

    def title(self, body="", *a, **k):
        self._rec("title", str(body))

    def header(self, body="", *a, **k):
        self._rec("header", str(body))

    def subheader(self, body="", *a, **k):
        self._rec("subheader", str(body))

    def info(self, body="", *a, **k):
        self._rec("info", str(body))

    def warning(self, body="", *a, **k):
        self._rec("warning", str(body))

    def error(self, body="", *a, **k):
        self._rec("error", str(body))

    def success(self, body="", *a, **k):
        self._rec("success", str(body))

    def metric(self, label, value, *a, **k):
        self._rec("metric", str(label), str(value))

    def progress(self, value=0, text=None, **k):
        self._rec("progress", float(value), str(text or ""))
        return self._child()  # a handle: the page calls .progress() / .empty() on it

    def data_editor(self, df, *a, **k):
        # Recorded as a table: an editor's initial contents are what it draws.
        self._rec("table", df, {})
        return df

    def plotly_chart(self, fig, *a, **k):
        traces = []
        for t in getattr(fig, "data", ()) or ():
            x = getattr(t, "x", None)
            y = getattr(t, "y", None)
            # Arrays, not truth-tested: numpy refuses `array or ()`.
            x = [] if x is None else list(x)
            y = [] if y is None else list(y)
            traces.append((getattr(t, "name", None), len(x),
                           [round(float(v), 4) for v in x if _num(v)][:400],
                           [round(float(v), 4) for v in y if _num(v)][:400]))
        self._rec("plotly", traces)

    def dataframe(self, df, *a, **k):
        # A pandas Styler's repr is a memory address, which moves on every
        # run; the frame it styles is the figure.
        data = getattr(df, "data", None)
        if data is not None and not isinstance(df, (list, dict)):
            df = data
        self._rec("dataframe", df)

    def stop(self):
        raise StopRender()

    def rerun(self):
        raise StopRender()

    def divider(self):
        self._rec("divider")

    # -- layout ---------------------------------------------------------------
    def columns(self, spec, *a, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [self._child() for _ in range(n)]

    def tabs(self, labels):
        return [self._child() for _ in labels]

    def expander(self, *a, **k):
        return self._child()

    def container(self, *a, **k):
        return self._child()

    def empty(self, *a, **k):
        return self._child()

    def spinner(self, *a, **k):
        return self._child()

    def form(self, *a, **k):
        return self._child()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    # -- widgets: the default, unless overridden -------------------------------
    def text_input(self, label, value="", key=None, **k):
        return self._override(label, key, value)

    def checkbox(self, label, value=False, key=None, **k):
        return self._override(label, key, value)

    def toggle(self, label, value=False, key=None, **k):
        return self._override(label, key, value)

    def button(self, label, key=None, **k):
        return self._override(label, key, False)

    def form_submit_button(self, label="Submit", key=None, **k):
        return self._override(label, key, False)

    def radio(self, label, options, index=0, key=None, **k):
        opts = list(options)
        return self._override(label, key, opts[index] if opts else None)

    def selectbox(self, label, options, index=0, key=None, **k):
        opts = list(options)
        return self._override(label, key, opts[index or 0] if opts else None)

    def multiselect(self, label, options, default=None, key=None, **k):
        return self._override(label, key, list(default or []))

    # Streamlit's own positional order: label, min, max, value, step.
    def slider(self, label, min_value=None, max_value=None, value=None, step=None,
               format=None, key=None, **k):
        return self._override(label, key, value if value is not None else min_value)

    def select_slider(self, label, options=(), value=None, key=None, **k):
        opts = list(options)
        return self._override(label, key, value if value is not None
                              else (opts[0] if opts else None))

    def number_input(self, label, min_value=None, max_value=None, value=None, step=None,
                     format=None, key=None, **k):
        return self._override(label, key, value if value is not None else min_value)

    def __getattr__(self, name):
        # Anything else -- st.html, st.toast, column_config... -- records the
        # call and answers with another FakeSt, so nothing raises.
        def call(*a, **k):
            self._rec(name)
            return self._child()
        return call


def _num(v) -> bool:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return f == f and f not in (float("inf"), float("-inf"))
