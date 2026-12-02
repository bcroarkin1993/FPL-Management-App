"""Golden numbers: the "the new number equals the old number" gate.

The React migration moves logic out of Streamlit pages into services and puts a
new frontend in front of them. None of that is allowed to move a figure, and the
failure this codebase keeps paying for is never a crash -- it is a plausible
wrong number. So before anything moves, freeze what the app computes today and
diff against it after every step.

This app's inputs are live feeds, which is why it cannot copy Personal Finance's
harness as is. `replay.py` records every HTTP response once, pins the clock to
the moment of recording, and snapshots the archives, so a later run computes
from byte-identical inputs. `figures.py` is what gets frozen;
`scripts/golden_numbers.py` is the command line.

Everything it writes lives in `.golden/`, which is gitignored: the recording
holds league standings and manager names, which this public repo keeps out of
git for the same reason `league_settings.json` is ignored.
"""
