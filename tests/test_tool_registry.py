
import pytest

from backend.tools.registry import (
    DuplicateToolError,
    InvalidToolDefinitionError,
    ToolDefinition,
    ToolNotFoundError,
    ToolRegistry,
)


def sample_handler(value=None):
    return {"result": value}


def make_tool(
    name="calculator",
    description="Performs basic calculations.",
    enabled=True,
):
    return ToolDefinition(
        name=name,
        description=description,
        input_schema={
            "type": "object",
            "properties": {
                "value": {"type": "number"}
            },
        },
        handler=sample_handler,
        enabled=enabled,
    )


def test_register_tool_success():
    registry = ToolRegistry()
    tool = make_tool()

    registry.register(tool)

    assert registry.count() == 1
    assert registry.exists("calculator")
    assert registry.get("calculator") == tool


def test_register_duplicate_tool_raises_error():
    registry = ToolRegistry()
    registry.register(make_tool())

    with pytest.raises(DuplicateToolError):
        registry.register(make_tool())


@pytest.mark.parametrize(
    "name",
    [
        "",
        "   ",
        " calculator",
        "calculator ",
        "calculator-tool",
    ],
)
def test_register_invalid_tool_name(name):
    registry = ToolRegistry()

    with pytest.raises(InvalidToolDefinitionError):
        registry.register(make_tool(name=name))


def test_register_invalid_tool_description():
    registry = ToolRegistry()

    with pytest.raises(InvalidToolDefinitionError):
        registry.register(make_tool(description="   "))


def test_register_invalid_schema():
    registry = ToolRegistry()

    tool = ToolDefinition(
        name="calculator",
        description="Performs calculations.",
        input_schema=[],
        handler=sample_handler,
    )

    with pytest.raises(InvalidToolDefinitionError):
        registry.register(tool)


def test_register_non_callable_handler():
    registry = ToolRegistry()

    tool = ToolDefinition(
        name="calculator",
        description="Performs calculations.",
        input_schema={},
        handler=None,
    )

    with pytest.raises(InvalidToolDefinitionError):
        registry.register(tool)


def test_get_unknown_tool_raises_error():
    registry = ToolRegistry()

    with pytest.raises(ToolNotFoundError):
        registry.get("unknown")


def test_disabled_tool_is_not_available():
    registry = ToolRegistry()
    registry.register(make_tool(enabled=False))

    assert registry.count() == 0
    assert registry.exists("calculator") is False

    with pytest.raises(ToolNotFoundError):
        registry.get("calculator")


def test_list_tools_returns_only_enabled_tools():
    registry = ToolRegistry()

    registry.register(make_tool("calculator"))
    registry.register(make_tool("python_executor", enabled=False))
    registry.register(make_tool("search"))

    tools = registry.list_tools()

    assert len(tools) == 2
    assert {tool.name for tool in tools} == {
        "calculator",
        "search",
    }


def test_unregister_existing_tool():
    registry = ToolRegistry()
    registry.register(make_tool())

    assert registry.unregister("calculator") is True
    assert registry.count() == 0
    assert registry.exists("calculator") is False


def test_unregister_unknown_tool():
    registry = ToolRegistry()

    assert registry.unregister("unknown") is False


def test_registry_rejects_non_tool_definition():
    registry = ToolRegistry()

    with pytest.raises(InvalidToolDefinitionError):
        registry.register({"name": "calculator"})
