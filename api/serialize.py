"""One way to turn the services' Python into JSON.

The services return pandas frames, numpy scalars, dataclasses and datetimes.
FastAPI's encoder handles none of those the way this app needs, and the two
mistakes that matter are both silent:

* **NaN is not JSON.** Left alone it either raises or reaches the browser as a
  bare ``NaN`` token that `JSON.parse` rejects. Here it is ``null``, which is
  what "no value" means everywhere else in the app.
* **A naive timestamp reads as local time in the browser.** Datetimes go out
  as ISO 8601, and a naive one is assumed UTC -- the convention
  ``ffp_feed.parse_updated`` already uses -- so an age computed from it in the
  browser cannot be off by the reader's offset.

Every router returns through :func:`jsonable`, so these rules hold for every
endpoint rather than for the ones that remembered.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np
import pandas as pd


def jsonable(v: Any) -> Any:
    """``v`` as plain JSON types, recursively."""
    if v is None or isinstance(v, (str, bool)):
        return v
    if isinstance(v, pd.DataFrame):
        return records(v)
    if isinstance(v, pd.Series):
        return [jsonable(x) for x in v.tolist()]
    if is_dataclass(v) and not isinstance(v, type):
        return jsonable(asdict(v))
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [jsonable(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float):
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(v, int):
        return v
    if isinstance(v, (pd.Timestamp, dt.datetime)):
        if pd.isna(v):
            return None
        if v.tzinfo is None:
            v = v.replace(tzinfo=dt.timezone.utc)
        return v.isoformat()
    if isinstance(v, dt.date):
        return v.isoformat()
    if v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, np.ndarray):
        return [jsonable(x) for x in v.tolist()]
    return str(v)


def records(df: pd.DataFrame) -> list:
    """A frame as a list of row objects, columns in order.

    A named index is data (Draft standings index on Rank) and becomes a column.
    """
    if df is None:
        return []
    if df.index.name is not None:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    return [{c: jsonable(x) for c, x in zip(cols, row)}
            for row in df.itertuples(index=False, name=None)]


def table(df: pd.DataFrame) -> dict:
    """``{columns, rows}``: the column order matters to a table, and a list of
    objects alone does not carry it reliably across every client."""
    if df is None:
        return {"columns": [], "rows": []}
    if df.index.name is not None:
        df = df.reset_index()
    return {"columns": [str(c) for c in df.columns], "rows": records(df)}
