
from typing import Any

from backend.tools.python_executor import PythonExecutor
from backend.tools.registry import ToolDefinition, ToolRegistry


PYTHON_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "code": {
            "type": "string",
            "description": "Python code to execute in an isolated container.",
            "minLength": 1,
            "maxLength": 20000,
        }
    },
    "required": ["code"],
    "additionalProperties": False,
}


def register_default_tools(
    registry: ToolRegistry,
    python_executor: PythonExecutor | None = None,
) -> ToolRegistry:
    """
    Register NeuroRoute's default tools.

    The Python executor uses Docker-based isolation.
    This function registers the tool but does not execute code.
    """
    executor = python_executor or PythonExecutor()

    def execute_python(code: str) -> dict[str, Any]:
        result = executor.execute(code)

        return {
            "success": result.success,
            "output": result.output,
            "error": result.error,
            "execution_time_ms": result.execution_time_ms,
        }

    python_tool = ToolDefinition(
        name="python_executor",
        description=(
            "Executes Python code inside a resource-limited, "
            "network-isolated Docker container."
        ),
        input_schema=PYTHON_TOOL_SCHEMA,
        handler=execute_python,
        enabled=True,
    )

    registry.register(python_tool)

    return registry
