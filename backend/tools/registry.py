
from dataclasses import dataclass
from typing import Any, Callable


class ToolRegistryError(Exception):
    """Base exception for tool registry errors."""


class DuplicateToolError(ToolRegistryError):
    """Raised when a tool name is already registered."""


class ToolNotFoundError(ToolRegistryError):
    """Raised when a requested tool does not exist."""


class InvalidToolDefinitionError(ToolRegistryError):
    """Raised when a tool definition is invalid."""


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., Any]
    enabled: bool = True


class ToolRegistry:
    """Registry for controlled application tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        if not isinstance(tool, ToolDefinition):
            raise InvalidToolDefinitionError(
                "Expected a ToolDefinition instance."
            )

        if not tool.name or not tool.name.strip():
            raise InvalidToolDefinitionError(
                "Tool name cannot be empty."
            )

        if tool.name != tool.name.strip():
            raise InvalidToolDefinitionError(
                "Tool name cannot contain surrounding whitespace."
            )

        if not tool.name.replace("_", "").isalnum():
            raise InvalidToolDefinitionError(
                "Tool name must contain only letters, numbers, and underscores."
            )

        if not tool.description or not tool.description.strip():
            raise InvalidToolDefinitionError(
                "Tool description cannot be empty."
            )

        if not isinstance(tool.input_schema, dict):
            raise InvalidToolDefinitionError(
                "Tool input schema must be a dictionary."
            )

        if not callable(tool.handler):
            raise InvalidToolDefinitionError(
                "Tool handler must be callable."
            )

        if tool.name in self._tools:
            raise DuplicateToolError(
                f"Tool '{tool.name}' is already registered."
            )

        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition:
        tool = self._tools.get(name)

        if tool is None or not tool.enabled:
            raise ToolNotFoundError(
                f"Tool '{name}' is not available."
            )

        return tool

    def list_tools(self) -> list[ToolDefinition]:
        return [
            tool
            for tool in self._tools.values()
            if tool.enabled
        ]

    def unregister(self, name: str) -> bool:
        return self._tools.pop(name, None) is not None

    def exists(self, name: str) -> bool:
        tool = self._tools.get(name)
        return tool is not None and tool.enabled

    def count(self) -> int:
        return len(self.list_tools())
