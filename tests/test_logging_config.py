
import json
import logging

import structlog

from backend.core.logging_config import configure_logging


def test_configure_logging_sets_root_log_level():
    configure_logging("DEBUG")

    root_logger = logging.getLogger()

    assert root_logger.level == logging.DEBUG


def test_configure_logging_defaults_to_info_for_invalid_level():
    configure_logging("INVALID")

    root_logger = logging.getLogger()

    assert root_logger.level == logging.INFO


def test_configure_logging_adds_stdout_handler():
    configure_logging("INFO")

    root_logger = logging.getLogger()

    assert len(root_logger.handlers) >= 1
    assert isinstance(root_logger.handlers[0], logging.StreamHandler)


def test_configure_logging_uses_json_formatter(capsys):
    configure_logging("INFO")

    logger = logging.getLogger("neuroroute.logging.test")
    logger.info("logging_test_event")

    captured = capsys.readouterr()

    log_entry = json.loads(captured.out.strip())

    assert log_entry["event"] == "logging_test_event"
    assert log_entry["level"] == "info"
    assert "timestamp" in log_entry


def test_configure_logging_configures_structlog(capsys):
    configure_logging("INFO")

    logger = structlog.get_logger("neuroroute.structlog.test")
    logger.info("structlog_test_event")

    captured = capsys.readouterr()

    log_entry = json.loads(captured.out.strip())

    assert log_entry["event"] == "structlog_test_event"
    assert log_entry["level"] == "info"
    assert "timestamp" in log_entry


def test_configure_logging_includes_bound_context(capsys):
    configure_logging("INFO")

    logger = structlog.get_logger("neuroroute.context.test")
    logger.bind(request_id="test-request-123").info(
        "context_test_event"
    )

    captured = capsys.readouterr()

    log_entry = json.loads(captured.out.strip())

    assert log_entry["event"] == "context_test_event"
    assert log_entry["request_id"] == "test-request-123"
