
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from backend.tools.python_executor import (
    PythonExecutionTimeoutError,
    PythonExecutor,
    PythonExecutorUnavailableError,
)


def make_process(return_code=0, stdout="2\n", stderr=""):
    process = MagicMock()
    process.stdin = MagicMock()
    process.stdin.closed = False
    process.stdout = MagicMock()
    process.stderr = MagicMock()

    process.stdout.read.side_effect = [stdout, ""]
    process.stderr.read.side_effect = [stderr, ""]

    process.wait.return_value = return_code

    return process


def execute_with_mock(executor, process, code="print(1 + 1)"):
    with (
        patch.object(executor, "is_available", return_value=True),
        patch(
            "backend.tools.python_executor.subprocess.Popen",
            return_value=process,
        ),
    ):
        return executor.execute(code)


def test_execute_success():
    executor = PythonExecutor()
    process = make_process()

    with (
        patch.object(executor, "is_available", return_value=True),
        patch(
            "backend.tools.python_executor.subprocess.Popen",
            return_value=process,
        ) as mock_popen,
    ):
        result = executor.execute("print(1 + 1)")

    assert result.success is True
    assert result.output == "2\n"
    assert result.error is None
    assert result.execution_time_ms >= 0

    mock_popen.assert_called_once()


def test_execute_python_error():
    executor = PythonExecutor()
    process = make_process(
        return_code=1,
        stdout="",
        stderr="NameError: unknown variable",
    )

    result = execute_with_mock(
        executor,
        process,
        "print(unknown)",
    )

    assert result.success is False
    assert result.output == ""
    assert "NameError" in result.error


def test_execute_rejects_empty_code():
    executor = PythonExecutor()

    with pytest.raises(ValueError):
        executor.execute("")


def test_execute_rejects_non_string_code():
    executor = PythonExecutor()

    with pytest.raises(ValueError):
        executor.execute(None)


def test_execute_rejects_oversized_code():
    executor = PythonExecutor()

    with pytest.raises(ValueError):
        executor.execute("x" * 20001)


def test_execute_rejects_unavailable_docker():
    executor = PythonExecutor()

    with (
        patch.object(executor, "is_available", return_value=False),
        pytest.raises(PythonExecutorUnavailableError),
    ):
        executor.execute("print(1)")


def test_execute_handles_timeout():
    executor = PythonExecutor()
    process = make_process()

    process.wait.side_effect = subprocess.TimeoutExpired(
        cmd="docker",
        timeout=10,
    )

    with (
        patch.object(executor, "is_available", return_value=True),
        patch(
            "backend.tools.python_executor.subprocess.Popen",
            return_value=process,
        ),
        patch("backend.tools.python_executor.subprocess.run"),
        pytest.raises(PythonExecutionTimeoutError),
    ):
        executor.execute("while True: pass")

    process.kill.assert_called_once()


def test_execute_handles_docker_process_error():
    executor = PythonExecutor()

    with (
        patch.object(executor, "is_available", return_value=True),
        patch(
            "backend.tools.python_executor.subprocess.Popen",
            side_effect=OSError("Docker unavailable"),
        ),
        pytest.raises(PythonExecutorUnavailableError),
    ):
        executor.execute("print(1)")


def test_executor_rejects_invalid_timeout():
    with pytest.raises(ValueError):
        PythonExecutor(timeout_seconds=0)


@pytest.mark.parametrize("value", [True, False, 1.5, "10", None])
def test_executor_rejects_invalid_timeout_types(value):
    with pytest.raises(ValueError):
        PythonExecutor(timeout_seconds=value)


def test_executor_rejects_invalid_output_limit():
    with pytest.raises(ValueError):
        PythonExecutor(max_output_chars=0)


@pytest.mark.parametrize("value", [True, False, 1.5, "100", None])
def test_executor_rejects_invalid_output_limit_types(value):
    with pytest.raises(ValueError):
        PythonExecutor(max_output_chars=value)


def test_executor_rejects_invalid_memory_limit():
    with pytest.raises(ValueError):
        PythonExecutor(memory_limit="invalid")


@pytest.mark.parametrize(
    "value",
    ["0m", "-128m", "128", "128mb", "", " 128m", None],
)
def test_executor_rejects_invalid_memory_limit_values(value):
    with pytest.raises(ValueError):
        PythonExecutor(memory_limit=value)


def test_executor_accepts_valid_memory_limits():
    for value in ("64m", "128M", "1g", "512k"):
        executor = PythonExecutor(memory_limit=value)
        assert executor.memory_limit == value


def test_executor_rejects_invalid_cpu_limit():
    with pytest.raises(ValueError):
        PythonExecutor(cpu_limit="invalid")


@pytest.mark.parametrize(
    "value",
    ["0", "-1", "17", "nan", "inf", "", None],
)
def test_executor_rejects_invalid_cpu_limit_values(value):
    with pytest.raises(ValueError):
        PythonExecutor(cpu_limit=value)


def test_executor_accepts_valid_cpu_limit():
    executor = PythonExecutor(cpu_limit="2.5")

    assert executor.cpu_limit == "2.5"


def test_executor_rejects_empty_image():
    with pytest.raises(ValueError):
        PythonExecutor(image="   ")


def test_output_is_limited():
    executor = PythonExecutor(max_output_chars=5)
    process = make_process(stdout="123456789")

    result = execute_with_mock(
        executor,
        process,
        "print('123456789')",
    )

    assert result.output == "12345"


def test_exact_output_limit_is_not_reported_as_truncated():
    executor = PythonExecutor(max_output_chars=5)
    process = make_process(stdout="12345")

    with (
        patch.object(executor, "is_available", return_value=True),
        patch(
            "backend.tools.python_executor.subprocess.Popen",
            return_value=process,
        ),
        patch(
            "backend.tools.python_executor.logger.info"
        ) as mock_log,
    ):
        result = executor.execute("print('12345')")

    assert result.output == "12345"
    mock_log.assert_called_once()
    assert mock_log.call_args.kwargs["output_truncated"] is False


def test_output_over_limit_is_reported_as_truncated():
    executor = PythonExecutor(max_output_chars=5)
    process = make_process(stdout="123456")

    with (
        patch.object(executor, "is_available", return_value=True),
        patch(
            "backend.tools.python_executor.subprocess.Popen",
            return_value=process,
        ),
        patch(
            "backend.tools.python_executor.logger.info"
        ) as mock_log,
    ):
        result = executor.execute("print('123456')")

    assert result.output == "12345"
    mock_log.assert_called_once()
    assert mock_log.call_args.kwargs["output_truncated"] is True


def test_combined_stdout_and_stderr_output_is_limited():
    executor = PythonExecutor(max_output_chars=5)
    process = make_process(
        return_code=1,
        stdout="12345",
        stderr="67890",
    )

    result = execute_with_mock(executor, process)

    assert len(result.output) + len(result.error) == 5


def test_docker_command_contains_security_restrictions():
    executor = PythonExecutor()

    command = executor._build_command("neuroroute-test")

    assert "--network=none" in command
    assert "--read-only" in command
    assert "--cap-drop=ALL" in command
    assert "--security-opt=no-new-privileges" in command
    assert "--pids-limit=32" in command
    assert "--memory" in command
    assert "--memory-swap" in command
    assert "--cpus" in command
    assert "--user=65534:65534" in command
    assert "--pull=never" in command
    assert "neuroroute-test" in command


def test_docker_command_uses_isolated_python():
    executor = PythonExecutor()

    command = executor._build_command("neuroroute-test")

    assert "-I" in command
    assert "-S" in command
    assert "python" in command


def test_docker_command_uses_unique_container_names():
    executor = PythonExecutor()

    first_command = executor._build_command(
        "neuroroute-python-first"
    )
    second_command = executor._build_command(
        "neuroroute-python-second"
    )

    assert first_command != second_command


def test_timeout_attempts_container_cleanup():
    executor = PythonExecutor()
    process = make_process()

    process.wait.side_effect = subprocess.TimeoutExpired(
        cmd="docker",
        timeout=10,
    )

    with (
        patch.object(executor, "is_available", return_value=True),
        patch(
            "backend.tools.python_executor.subprocess.Popen",
            return_value=process,
        ),
        patch(
            "backend.tools.python_executor.subprocess.run"
        ) as mock_run,
        pytest.raises(PythonExecutionTimeoutError),
    ):
        executor.execute("while True: pass")

    mock_run.assert_called_once()

    cleanup_command = mock_run.call_args.args[0]

    assert cleanup_command[:3] == [
        "docker",
        "rm",
        "--force",
    ]


def test_timeout_cleanup_failure_does_not_mask_timeout():
    executor = PythonExecutor()
    process = make_process()

    process.wait.side_effect = subprocess.TimeoutExpired(
        cmd="docker",
        timeout=10,
    )

    with (
        patch.object(executor, "is_available", return_value=True),
        patch(
            "backend.tools.python_executor.subprocess.Popen",
            return_value=process,
        ),
        patch(
            "backend.tools.python_executor.subprocess.run",
            side_effect=OSError("Docker cleanup failed"),
        ),
        pytest.raises(PythonExecutionTimeoutError),
    ):
        executor.execute("while True: pass")

    process.kill.assert_called_once()
