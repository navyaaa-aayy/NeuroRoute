
from functools import lru_cache

from backend.tools.default_tools import register_default_tools
from backend.tools.execution_service import ToolExecutionService
from backend.tools.registry import ToolRegistry


@lru_cache(maxsize=1)
def get_tool_registry() -> ToolRegistry:
    """Create and cache the application's shared tool registry."""
    registry = ToolRegistry()
    register_default_tools(registry)
    return registry


@lru_cache(maxsize=1)
def get_tool_execution_service() -> ToolExecutionService:
    """Return the shared controlled tool execution service."""
    return ToolExecutionService(get_tool_registry())
