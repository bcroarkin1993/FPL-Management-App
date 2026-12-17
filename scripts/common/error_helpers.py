"""
Lightweight error-handling helpers for the FPL Management App.

* ``get_logger(name)`` — returns a stdlib logger that writes to stderr
  (visible in the terminal / container logs).
* ``show_api_error(context, …)`` — renders a user-facing ``st.error``
  with an actionable hint and optionally logs the exception.

NOTE: ``@st.cache_data`` functions must NOT call ``st.error`` / ``st.warning``
(Streamlit caches return values, not side effects).  Those functions should
use ``get_logger().warning(…)`` only.  Page-level (non-cached) functions
may use ``show_api_error(…)`` for user-facing messages.
"""

import logging


def get_logger(name: str = "fpl_app") -> logging.Logger:
    """App-wide logger with a StreamHandler (visible in terminal / container logs)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


