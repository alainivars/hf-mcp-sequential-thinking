"""Tests for application logging setup."""

import logging.config

from src.sequential_thinking import log as log_module
from src.sequential_thinking.settings import settings


def test_setup_logging_creates_missing_log_directory(monkeypatch, tmp_path):
    log_dir = tmp_path / "nested" / "logs"
    monkeypatch.setattr(settings, "log_folder", str(log_dir))

    def check_directory_before_config(_config):
        assert log_dir.is_dir()

    monkeypatch.setattr(logging.config, "dictConfig", check_directory_before_config)
    log_module.setup_logging()
