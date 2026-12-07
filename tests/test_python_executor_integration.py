
import pytest

from backend.tools.python_executor import (
    PythonExecutor,
)


@pytest.fixture
def executor():
    instance = PythonExecutor(
        image="python:3.11-slim",
        timeout_seconds=30,
        memory_limit="128m",
        cpu_limit="0.5",
    )

    if not instance.is_available():
        pytest.skip("Docker CLI is unavailable.")

    return instance


def test_real_docker_python_execution(executor):
    result = executor.execute(
        "print('NeuroRoute real Docker execution successful!')"
    )

    assert result.success is True
    assert "NeuroRoute real Docker execution successful!" in result.output
    assert result.error is None
    assert result.execution_time_ms > 0


def test_real_docker_execution_error(executor):
    result = executor.execute(
        "raise ValueError('Integration test error')"
    )

    assert result.success is False
    assert result.error is not None
    assert "ValueError" in result.error


def test_real_docker_execution_timeout(executor):
    executor.timeout_seconds = 2

    with pytest.raises(Exception) as exc_info:
        executor.execute("while True: pass")

    assert "time limit" in str(exc_info.value).lower()
