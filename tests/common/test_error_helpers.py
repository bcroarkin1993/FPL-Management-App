"""Tests for scripts/common/error_helpers.py."""

import logging

from scripts.common.error_helpers import get_logger


class TestGetLogger:
    def test_returns_logger(self):
        logger = get_logger("test_module")
        assert isinstance(logger, logging.Logger)
        assert logger.name == "test_module"

    def test_no_duplicate_handlers(self):
        """Calling get_logger multiple times shouldn't add duplicate handlers."""
        logger = get_logger("test_no_dup")
        handler_count = len(logger.handlers)
        get_logger("test_no_dup")
        assert len(logger.handlers) == handler_count

    def test_default_name(self):
        logger = get_logger()
        assert logger.name == "fpl_app"


