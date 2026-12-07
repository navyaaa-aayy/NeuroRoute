
from backend.tools.default_tools import register_default_tools
from backend.tools.python_executor import PythonExecutionResult
from backend.tools.registry import ToolRegistry


class FakePythonExecutor:
    def __init__(self):
        self.received_code = None

    def execute(self, code):
        self.received_code = code

        return PythonExecutionResult(
            success=True,
            output="2\n",
            error=None,
            execution_time_ms=12.5,
        )


def test_register_default_tools():
    registry = ToolRegistry()

    result = register_default_tools(registry)

    assert result is registry
    assert registry.exists("python_executor")
    assert registry.count() == 1


def test_python_tool_has_correct_definition():
    registry = ToolRegistry()

    register_default_tools(registry)

    tool = registry.get("python_executor")

    assert tool.name == "python_executor"
    assert callable(tool.handler)
    assert tool.enabled is True
    assert "code" in tool.input_schema["properties"]
    assert tool.input_schema["required"] == ["code"]


def test_python_tool_executes_code():
    registry = ToolRegistry()
    executor = FakePythonExecutor()

    register_default_tools(registry, executor)

    tool = registry.get("python_executor")
    result = tool.handler(code="print(1 + 1)")

    assert executor.received_code == "print(1 + 1)"
    assert result["success"] is True
    assert result["output"] == "2\n"
    assert result["error"] is None
    assert result["execution_time_ms"] == 12.5


def test_python_tool_returns_execution_failure():
    class FailedPythonExecutor:
        def execute(self, code):
            return PythonExecutionResult(
                success=False,
                output="",
                error="NameError: unknown variable",
                execution_time_ms=5.0,
            )

    registry = ToolRegistry()

    register_default_tools(registry, FailedPythonExecutor())

    tool = registry.get("python_executor")
    result = tool.handler(code="print(unknown)")

    assert result["success"] is False
    assert result["error"] == "NameError: unknown variable"


def test_registering_default_tools_twice_raises_error():
    import pytest
    from backend.tools.registry import DuplicateToolError

    registry = ToolRegistry()

    register_default_tools(registry)

    with pytest.raises(DuplicateToolError):
        register_default_tools(registry)
