
import pytest

from backend.tools.tool_manager import get_tool_execution_service


@pytest.fixture
def tool_service():
    get_tool_execution_service.cache_clear()

    yield get_tool_execution_service()

    get_tool_execution_service.cache_clear()


@pytest.fixture
def docker_available(tool_service):
    executor = (
        tool_service.registry
        .get("python_executor")
        .handler.__closure__
    )

    if not executor:
        pytest.skip("Unable to inspect the registered Python executor.")

    python_executor = next(
        cell.cell_contents
        for cell in executor
        if hasattr(cell.cell_contents, "is_available")
    )

    if not python_executor.is_available():
        pytest.skip("Docker CLI is unavailable.")

    return python_executor


def test_application_tool_orchestration_executes_python(
    tool_service,
    docker_available,
):
    result = tool_service.execute(
        "python_executor",
        {"code": "print(10 + 20)"},
    )

    assert result.success is True
    assert result.tool_name == "python_executor"
    assert result.output["success"] is True
    assert result.output["output"].strip() == "30"
    assert result.execution_time_ms > 0


def test_application_tool_orchestration_handles_python_error(
    tool_service,
    docker_available,
):
    result = tool_service.execute(
        "python_executor",
        {"code": "raise ValueError('integration failure')"},
    )

    assert result.success is True
    assert result.output["success"] is False
    assert "ValueError" in result.output["error"]
