
import math
import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass

import structlog


logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class PythonExecutionResult:
    success: bool
    output: str
    error: str | None
    execution_time_ms: float


class PythonExecutionError(Exception):
    """Base exception for Python execution errors."""


class PythonExecutorUnavailableError(PythonExecutionError):
    """Raised when Docker cannot be used."""


class PythonExecutionTimeoutError(PythonExecutionError):
    """Raised when Python execution exceeds its time limit."""


class PythonExecutor:
    def __init__(
        self,
        image: str = "python:3.11-slim",
        timeout_seconds: int = 10,
        memory_limit: str = "128m",
        cpu_limit: str = "0.5",
        max_output_chars: int = 10000,
    ):
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, int)
            or timeout_seconds <= 0
        ):
            raise ValueError("Timeout must be a positive integer.")

        if (
            isinstance(max_output_chars, bool)
            or not isinstance(max_output_chars, int)
            or max_output_chars <= 0
        ):
            raise ValueError("Output limit must be a positive integer.")

        if not isinstance(image, str) or not image.strip():
            raise ValueError("Docker image must be non-empty.")

        if not isinstance(memory_limit, str) or not re.fullmatch(
            r"[1-9]\d*[kKmMgG]",
            memory_limit,
        ):
            raise ValueError("Invalid Docker memory limit.")

        if not isinstance(cpu_limit, str):
            raise ValueError("Invalid Docker CPU limit.")

        try:
            parsed_cpu_limit = float(cpu_limit)
        except ValueError as exc:
            raise ValueError("Invalid Docker CPU limit.") from exc

        if (
            not math.isfinite(parsed_cpu_limit)
            or parsed_cpu_limit <= 0
            or parsed_cpu_limit > 16
        ):
            raise ValueError("Docker CPU limit must be between 0 and 16.")

        self.image = image.strip()
        self.timeout_seconds = timeout_seconds
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit
        self.max_output_chars = max_output_chars

    def is_available(self) -> bool:
        return shutil.which("docker") is not None

    def _build_command(self, container_name: str) -> list[str]:
        return [
            "docker",
            "run",
            "--name",
            container_name,
            "--rm",
            "-i",
            "--pull=never",
            "--network=none",
            "--memory",
            self.memory_limit,
            "--memory-swap",
            self.memory_limit,
            "--cpus",
            self.cpu_limit,
            "--pids-limit=32",
            "--read-only",
            "--tmpfs=/tmp:rw,noexec,nosuid,size=16m",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=65534:65534",
            self.image,
            "python",
            "-I",
            "-S",
            "-c",
            (
                "import sys; code = sys.stdin.read(); "
                "exec(compile(code, '<user-code>', 'exec'))"
            ),
        ]

    def execute(self, code: str) -> PythonExecutionResult:
        if not isinstance(code, str) or not code.strip():
            raise ValueError("Python code cannot be empty.")

        if len(code) > 20000:
            raise ValueError("Python code exceeds the maximum allowed size.")

        if not self.is_available():
            logger.error("python_execution_unavailable")
            raise PythonExecutorUnavailableError(
                "Docker is not installed or unavailable."
            )

        container_name = f"neuroroute-python-{uuid.uuid4().hex[:12]}"
        command = self._build_command(container_name)

        start_time = time.perf_counter()

        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            logger.error(
                "python_execution_start_failed",
                error_type=type(exc).__name__,
            )
            raise PythonExecutorUnavailableError(
                "Unable to start the Docker process."
            ) from exc

        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        total_output_size = 0
        output_truncated = False
        output_lock = threading.Lock()

        def drain_stream(stream, parts):
            nonlocal total_output_size, output_truncated

            while True:
                chunk = stream.read(4096)

                if not chunk:
                    break

                with output_lock:
                    remaining = self.max_output_chars - total_output_size

                    if remaining > 0:
                        accepted = chunk[:remaining]
                        parts.append(accepted)
                        total_output_size += len(accepted)

                    if len(chunk) > remaining:
                        output_truncated = True

        stdout_thread = threading.Thread(
            target=drain_stream,
            args=(process.stdout, stdout_parts),
            daemon=True,
        )

        stderr_thread = threading.Thread(
            target=drain_stream,
            args=(process.stderr, stderr_parts),
            daemon=True,
        )

        stdout_thread.start()
        stderr_thread.start()

        try:
            if process.stdin is None:
                raise PythonExecutionError(
                    "Docker stdin is unavailable."
                )

            process.stdin.write(code)
            process.stdin.close()

            return_code = process.wait(timeout=self.timeout_seconds)

        except subprocess.TimeoutExpired as exc:
            self._terminate_process(process, container_name)

            logger.warning(
                "python_execution_timeout",
                timeout_seconds=self.timeout_seconds,
                container_name=container_name,
                execution_time_ms=self._elapsed_ms(start_time),
            )

            raise PythonExecutionTimeoutError(
                "Python execution exceeded the time limit."
            ) from exc

        except (BrokenPipeError, OSError) as exc:
            self._terminate_process(process, container_name)

            logger.error(
                "python_execution_communication_failed",
                error_type=type(exc).__name__,
                container_name=container_name,
            )

            raise PythonExecutionError(
                "Failed to communicate with the Docker process."
            ) from exc

        finally:
            if process.stdin and not process.stdin.closed:
                process.stdin.close()

        stdout_thread.join()
        stderr_thread.join()

        output = "".join(stdout_parts)
        error = (
            "".join(stderr_parts)
            if return_code != 0
            else None
        )

        execution_time_ms = self._elapsed_ms(start_time)

        logger.info(
            "python_execution_completed",
            success=return_code == 0,
            container_name=container_name,
            execution_time_ms=execution_time_ms,
            output_truncated=output_truncated,
            return_code=return_code,
        )

        return PythonExecutionResult(
            success=return_code == 0,
            output=output,
            error=error,
            execution_time_ms=execution_time_ms,
        )

    def _terminate_process(
        self,
        process: subprocess.Popen,
        container_name: str,
    ) -> None:
        try:
            subprocess.run(
                [
                    "docker",
                    "rm",
                    "--force",
                    container_name,
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (
            OSError,
            ValueError,
            TypeError,
            subprocess.TimeoutExpired,
        ):
            logger.warning(
                "python_execution_container_cleanup_failed",
                container_name=container_name,
            )

        try:
            process.kill()
        except OSError:
            pass

        try:
            process.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            logger.warning(
                "python_execution_process_cleanup_failed",
                container_name=container_name,
            )

        for stream in (process.stdout, process.stderr):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass

    @staticmethod
    def _elapsed_ms(start_time: float) -> float:
        return (time.perf_counter() - start_time) * 1000
