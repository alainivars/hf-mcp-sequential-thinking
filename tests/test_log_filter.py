"""Tests for sensitive-data masking (1.0.0 plan, Task 4).

Covers: mask patterns/keys, fail-closed behavior when masking breaks, and
that every handler in the logging config (console + the three rotating file
handlers) carries the sensitive-data filter.
"""

import logging

from src.sequential_thinking.log_config import LOGGING_CONFIG
from src.sequential_thinking.sensitive_data_filter import SensitiveDataFilter


def _make_record(msg, args=None):
    if isinstance(args, dict):
        # Mimic the logger path: logger.error(msg, d) wraps d in a tuple via
        # *args, and LogRecord unwraps a sole Mapping argument back to d.
        # Passing a bare single-key dict to the constructor would crash on
        # its internal args[0] probe, so wrap dicts exactly as logging does.
        args = (args,)
    return logging.LogRecord(
        name="team",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=msg,
        args=args,
        func="test_func",
        exc_info=None,
    )


class TestMasking:
    def test_masks_token_pattern_in_message(self):
        record = _make_record("connecting with token=supersecret123; done")
        assert SensitiveDataFilter().filter(record)
        assert "supersecret123" not in record.msg
        assert "token=******" in record.msg

    def test_masks_api_key_pattern_in_message(self):
        record = _make_record("client api_key=abc123; ready")
        assert SensitiveDataFilter().filter(record)
        assert "abc123" not in record.msg
        assert "api_key=******" in record.msg

    def test_masks_sensitive_dict_keys(self):
        record = _make_record(
            "request headers %s",
            {"authorization": "Bearer secret-token", "method": "POST"},
        )
        assert SensitiveDataFilter().filter(record)
        masked_args = record.args
        assert isinstance(masked_args, dict)
        assert masked_args["authorization"] == "******"
        assert masked_args["method"] == "POST"

    def test_masks_nested_dict_values(self):
        record = _make_record(
            "payload %s", {"headers": {"api_key": "abc123"}, "method": "POST"}
        )
        assert SensitiveDataFilter().filter(record)
        masked_args = record.args
        assert isinstance(masked_args, dict)
        assert "abc123" not in str(masked_args)


class TestFailClosed:
    def test_masking_error_replaces_record_with_placeholder(self, monkeypatch):
        filter_ = SensitiveDataFilter()

        def boom(message):
            raise RuntimeError("masking failed")

        monkeypatch.setattr(filter_, "mask_sensitive_msg", boom)
        record = _make_record("secret content here")

        assert filter_.filter(record) is True
        assert record.msg == SensitiveDataFilter.MASK_PLACEHOLDER
        assert record.args == ()
        assert "secret content" not in str(record.msg)

    def test_masking_error_in_args_also_fails_closed(self, monkeypatch):
        filter_ = SensitiveDataFilter()

        def boom(args):
            raise RuntimeError("masking failed")

        monkeypatch.setattr(filter_, "mask_sensitive_args", boom)
        record = _make_record("content", {"token": "abc"})

        assert filter_.filter(record) is True
        assert record.msg == SensitiveDataFilter.MASK_PLACEHOLDER
        assert record.args == ()


class TestHandlerCoverage:
    def test_every_configured_handler_masks_sensitive_data(self):
        for name, handler in LOGGING_CONFIG["handlers"].items():
            assert "sensitive_data_filter" in handler.get("filters", []), (
                f"handler '{name}' is missing the sensitive-data filter"
            )
