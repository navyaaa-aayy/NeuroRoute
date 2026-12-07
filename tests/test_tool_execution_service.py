
import pytest

from backend.tools.default_tools import register_default_tools
from backend.tools.execution_service import (
    ToolExecutionService,
    ToolInputValidationError,
)
from backend.tools.python_executor import PythonExecutionResult
from backend.tools.registry import ToolRegistry, ToolDefinition


class FakePythonExecutor:
    def execute(self, code):
        return PythonExecutionResult(
            success=True,
            output="2\n",
            error=None,
            execution_time_ms=10.0,
        )


def create_service():
    registry = ToolRegistry()
    register_default_tools(registry, FakePythonExecutor())
    return ToolExecutionService(registry)


def create_custom_service(schema):
    registry = ToolRegistry()

    registry.register(
        ToolDefinition(
            name="custom_tool",
            description="Custom validation test tool",
            input_schema=schema,
            handler=lambda **arguments: arguments,
        )
    )

    return ToolExecutionService(registry)


def test_execute_registered_tool():
    service = create_service()

    result = service.execute(
        "python_executor",
        {"code": "print(1 + 1)"},
    )

    assert result.success is True
    assert result.tool_name == "python_executor"
    assert result.output["output"] == "2\n"
    assert result.error is None


def test_reject_missing_required_argument():
    service = create_service()

    result = service.execute("python_executor", {})

    assert result.success is False
    assert result.error_type == "ToolInputValidationError"
    assert "Missing required argument" in result.error


def test_reject_unexpected_argument():
    service = create_service()

    result = service.execute(
        "python_executor",
        {"code": "print(1)", "extra": "value"},
    )

    assert result.success is False
    assert result.error_type == "ToolInputValidationError"


def test_reject_wrong_argument_type():
    service = create_service()

    result = service.execute(
        "python_executor",
        {"code": 123},
    )

    assert result.success is False
    assert "must be a string" in result.error


def test_reject_empty_code():
    service = create_service()

    result = service.execute(
        "python_executor",
        {"code": ""},
    )

    assert result.success is False
    assert "too short" in result.error


def test_reject_oversized_code():
    service = create_service()

    result = service.execute(
        "python_executor",
        {"code": "x" * 20001},
    )

    assert result.success is False
    assert "too long" in result.error


def test_unknown_tool_is_rejected():
    service = create_service()

    result = service.execute("unknown_tool", {})

    assert result.success is False
    assert result.error_type == "ToolNotFoundError"


def test_handler_exception_is_sanitized():
    registry = ToolRegistry()

    def failing_handler(value):
        raise RuntimeError("Sensitive internal detail")

    registry.register(
        ToolDefinition(
            name="failing_tool",
            description="Test failure handling",
            input_schema={
                "type": "object",
                "properties": {
                    "value": {"type": "string"}
                },
                "required": ["value"],
                "additionalProperties": False,
            },
            handler=failing_handler,
        )
    )

    service = ToolExecutionService(registry)
    result = service.execute("failing_tool", {"value": "test"})

    assert result.success is False
    assert result.error == "Tool execution failed."
    assert "Sensitive internal detail" not in result.error


def test_execution_time_is_recorded():
    service = create_service()

    result = service.execute(
        "python_executor",
        {"code": "print(1 + 1)"},
    )

    assert result.execution_time_ms >= 0


def test_invalid_tool_name_raises_value_error():
    service = create_service()

    with pytest.raises(ValueError):
        service.execute("", {})


def test_nested_object_validation_accepts_valid_arguments():
    service = create_custom_service({
        "type": "object",
        "properties": {
            "profile": {
                "type": "object",
                "properties": {
                    "age": {
                        "type": "integer",
                        "minimum": 18,
                    }
                },
                "required": ["age"],
                "additionalProperties": False,
            }
        },
        "required": ["profile"],
        "additionalProperties": False,
    })

    result = service.execute(
        "custom_tool",
        {"profile": {"age": 25}},
    )

    assert result.success is True
    assert result.output == {"profile": {"age": 25}}


def test_nested_object_rejects_missing_required_property():
    service = create_custom_service({
        "type": "object",
        "properties": {
            "profile": {
                "type": "object",
                "properties": {
                    "age": {"type": "integer"},
                },
                "required": ["age"],
                "additionalProperties": False,
            }
        },
        "required": ["profile"],
        "additionalProperties": False,
    })

    result = service.execute(
        "custom_tool",
        {"profile": {}},
    )

    assert result.success is False
    assert result.error_type == "ToolInputValidationError"
    assert "Missing required argument" in result.error


def test_nested_object_rejects_unexpected_property():
    service = create_custom_service({
        "type": "object",
        "properties": {
            "profile": {
                "type": "object",
                "properties": {
                    "age": {"type": "integer"},
                },
                "required": ["age"],
                "additionalProperties": False,
            }
        },
        "required": ["profile"],
        "additionalProperties": False,
    })

    result = service.execute(
        "custom_tool",
        {"profile": {"age": 25, "secret": "value"}},
    )

    assert result.success is False
    assert result.error_type == "ToolInputValidationError"


def test_array_validation_accepts_valid_items():
    service = create_custom_service({
        "type": "object",
        "properties": {
            "scores": {
                "type": "array",
                "items": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 100,
                },
                "minItems": 1,
                "maxItems": 3,
            }
        },
        "required": ["scores"],
        "additionalProperties": False,
    })

    result = service.execute(
        "custom_tool",
        {"scores": [75, 80.5, 90]},
    )

    assert result.success is True


def test_array_validation_rejects_wrong_item_type():
    service = create_custom_service({
        "type": "object",
        "properties": {
            "scores": {
                "type": "array",
                "items": {"type": "number"},
            }
        },
        "required": ["scores"],
        "additionalProperties": False,
    })

    result = service.execute(
        "custom_tool",
        {"scores": [75, "invalid", 90]},
    )

    assert result.success is False
    assert result.error_type == "ToolInputValidationError"


def test_array_validation_rejects_too_many_items():
    service = create_custom_service({
        "type": "object",
        "properties": {
            "scores": {
                "type": "array",
                "items": {"type": "integer"},
                "maxItems": 2,
            }
        },
        "required": ["scores"],
        "additionalProperties": False,
    })

    result = service.execute(
        "custom_tool",
        {"scores": [10, 20, 30]},
    )

    assert result.success is False
    assert "too many items" in result.error


def test_numeric_validation_rejects_value_below_minimum():
    service = create_custom_service({
        "type": "object",
        "properties": {
            "age": {
                "type": "integer",
                "minimum": 18,
            }
        },
        "required": ["age"],
        "additionalProperties": False,
    })

    result = service.execute(
        "custom_tool",
        {"age": 16},
    )

    assert result.success is False
    assert "below the minimum" in result.error


def test_numeric_validation_rejects_value_above_maximum():
    service = create_custom_service({
        "type": "object",
        "properties": {
            "age": {
                "type": "integer",
                "maximum": 100,
            }
        },
        "required": ["age"],
        "additionalProperties": False,
    })

    result = service.execute(
        "custom_tool",
        {"age": 120},
    )

    assert result.success is False
    assert "exceeds the maximum" in result.error


def test_string_pattern_validation_rejects_invalid_value():
    service = create_custom_service({
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "pattern": r"^[A-Z]{3}$",
            }
        },
        "required": ["code"],
        "additionalProperties": False,
    })

    result = service.execute(
        "custom_tool",
        {"code": "abc"},
    )

    assert result.success is False
    assert "invalid format" in result.error


def test_enum_validation_rejects_unsupported_value():
    service = create_custom_service({
        "type": "object",
        "properties": {
            "quality": {
                "type": "string",
                "enum": ["economy", "balanced", "premium"],
            }
        },
        "required": ["quality"],
        "additionalProperties": False,
    })

    result = service.execute(
        "custom_tool",
        {"quality": "ultra"},
    )

    assert result.success is False
    assert "unsupported value" in result.error


def test_enum_validation_accepts_supported_value():
    service = create_custom_service({
        "type": "object",
        "properties": {
            "quality": {
                "type": "string",
                "enum": ["economy", "balanced", "premium"],
            }
        },
        "required": ["quality"],
        "additionalProperties": False,
    })

    result = service.execute(
        "custom_tool",
        {"quality": "balanced"},
    )

    assert result.success is True


def test_malformed_schema_is_rejected():
    service = create_custom_service({
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
            }
        },
        "required": ["items"],
        "additionalProperties": False,
    })

    result = service.execute(
        "custom_tool",
        {"items": []},
    )

    assert result.success is False
    assert result.error_type == "ToolInputValidationError"
    assert "Array schema must define an item schema" in result.error


def test_unsupported_schema_constraint_is_rejected():
    service = create_custom_service({
        "type": "object",
        "properties": {
            "value": {
                "type": "string",
                "format": "email",
            }
        },
        "required": ["value"],
        "additionalProperties": False,
    })

    result = service.execute(
        "custom_tool",
        {"value": "test@example.com"},
    )

    assert result.success is False
    assert result.error_type == "ToolInputValidationError"
    assert "Unsupported tool input schema constraint" in result.error


def test_non_dictionary_arguments_are_rejected():
    service = create_service()

    result = service.execute(
        "python_executor",
        ["print(1 + 1)"],
    )

    assert result.success is False
    assert result.error_type == "ToolInputValidationError"
    assert "JSON object" in result.error
