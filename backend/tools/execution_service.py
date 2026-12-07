
import math
import re
import time
from dataclasses import dataclass
from typing import Any

from backend.tools.registry import ToolNotFoundError, ToolRegistry


class ToolInputValidationError(Exception):
    """Raised when tool arguments do not match the declared schema."""


@dataclass(frozen=True)
class ToolExecutionResult:
    success: bool
    tool_name: str
    output: Any = None
    error: str | None = None
    error_type: str | None = None
    execution_time_ms: float = 0.0


class ToolExecutionService:
    """Validates and executes registered NeuroRoute tools."""

    SUPPORTED_TYPES = {
        "object",
        "array",
        "string",
        "integer",
        "number",
        "boolean",
        "null",
    }

    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def _validate_schema_definition(
        self,
        schema: dict[str, Any],
    ) -> None:
        if not isinstance(schema, dict):
            raise ToolInputValidationError(
                "Invalid tool input schema."
            )

        schema_type = schema.get("type")

        if schema_type not in self.SUPPORTED_TYPES:
            raise ToolInputValidationError(
                "Unsupported tool input schema type."
            )

        if schema_type == "object":
            properties = schema.get("properties", {})
            required = schema.get("required", [])

            if not isinstance(properties, dict):
                raise ToolInputValidationError(
                    "Invalid tool input schema."
                )

            if not isinstance(required, list) or any(
                not isinstance(field, str)
                for field in required
            ):
                raise ToolInputValidationError(
                    "Invalid tool input schema."
                )

            if len(required) != len(set(required)):
                raise ToolInputValidationError(
                    "Invalid tool input schema."
                )

            if any(field not in properties for field in required):
                raise ToolInputValidationError(
                    "Invalid tool input schema."
                )

            additional = schema.get("additionalProperties", True)

            if not isinstance(additional, bool):
                raise ToolInputValidationError(
                    "Invalid tool input schema."
                )

            for field_schema in properties.values():
                self._validate_schema_definition(field_schema)

        elif schema_type == "array":
            items = schema.get("items")

            if not isinstance(items, dict):
                raise ToolInputValidationError(
                    "Array schema must define an item schema."
                )

            self._validate_schema_definition(items)

            for constraint in ("minItems", "maxItems"):
                value = schema.get(constraint)

                if value is not None and (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                ):
                    raise ToolInputValidationError(
                        "Invalid array schema constraint."
                    )

            minimum = schema.get("minItems")
            maximum = schema.get("maxItems")

            if (
                minimum is not None
                and maximum is not None
                and minimum > maximum
            ):
                raise ToolInputValidationError(
                    "Invalid array schema constraint."
                )

        elif schema_type == "string":
            for constraint in ("minLength", "maxLength"):
                value = schema.get(constraint)

                if value is not None and (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                ):
                    raise ToolInputValidationError(
                        "Invalid string schema constraint."
                    )

            minimum = schema.get("minLength")
            maximum = schema.get("maxLength")

            if (
                minimum is not None
                and maximum is not None
                and minimum > maximum
            ):
                raise ToolInputValidationError(
                    "Invalid string schema constraint."
                )

            pattern = schema.get("pattern")

            if pattern is not None:
                if not isinstance(pattern, str):
                    raise ToolInputValidationError(
                        "Invalid string schema pattern."
                    )

                try:
                    re.compile(pattern)
                except re.error:
                    raise ToolInputValidationError(
                        "Invalid string schema pattern."
                    ) from None

        elif schema_type in {"integer", "number"}:
            for constraint in ("minimum", "maximum"):
                value = schema.get(constraint)

                if value is not None and (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ToolInputValidationError(
                        "Invalid numeric schema constraint."
                    )

            minimum = schema.get("minimum")
            maximum = schema.get("maximum")

            if (
                minimum is not None
                and maximum is not None
                and minimum > maximum
            ):
                raise ToolInputValidationError(
                    "Invalid numeric schema constraint."
                )

        enum_values = schema.get("enum")

        if enum_values is not None:
            if not isinstance(enum_values, list) or not enum_values:
                raise ToolInputValidationError(
                    "Invalid enum schema constraint."
                )

        allowed_keys = {
            "type",
            "description",
            "properties",
            "required",
            "additionalProperties",
            "items",
            "minItems",
            "maxItems",
            "minLength",
            "maxLength",
            "minimum",
            "maximum",
            "pattern",
            "enum",
        }

        if set(schema) - allowed_keys:
            raise ToolInputValidationError(
                "Unsupported tool input schema constraint."
            )

    def _validate_value(
        self,
        schema: dict[str, Any],
        value: Any,
        field_path: str,
    ) -> None:
        expected_type = schema["type"]

        type_matches = {
            "object": lambda item: isinstance(item, dict),
            "array": lambda item: isinstance(item, list),
            "string": lambda item: isinstance(item, str),
            "integer": lambda item: (
                isinstance(item, int) and not isinstance(item, bool)
            ),
            "number": lambda item: (
                isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(item)
            ),
            "boolean": lambda item: isinstance(item, bool),
            "null": lambda item: item is None,
        }

        if not type_matches[expected_type](value):
            type_names = {
                "object": "an object",
                "array": "an array",
                "string": "a string",
                "integer": "an integer",
                "number": "a number",
                "boolean": "a boolean",
                "null": "null",
            }

            expected_description = type_names[expected_type]

            raise ToolInputValidationError(
                f"Argument '{field_path}' must be {expected_description}."
            )

        if expected_type == "object":
            properties = schema.get("properties", {})
            required = schema.get("required", [])

            missing = [
                field for field in required
                if field not in value
            ]

            if missing:
                raise ToolInputValidationError(
                    f"Missing required argument: "
                    f"{field_path}.{missing[0]}"
                )

            if schema.get("additionalProperties", True) is False:
                unexpected = set(value) - set(properties)

                if unexpected:
                    raise ToolInputValidationError(
                        f"Unexpected argument(s) in '{field_path}'."
                    )

            for field, item in value.items():
                field_schema = properties.get(field)

                if field_schema is not None:
                    self._validate_value(
                        field_schema,
                        item,
                        f"{field_path}.{field}",
                    )

        elif expected_type == "array":
            minimum = schema.get("minItems")
            maximum = schema.get("maxItems")

            if minimum is not None and len(value) < minimum:
                raise ToolInputValidationError(
                    f"Argument '{field_path}' has too few items."
                )

            if maximum is not None and len(value) > maximum:
                raise ToolInputValidationError(
                    f"Argument '{field_path}' has too many items."
                )

            item_schema = schema["items"]

            for index, item in enumerate(value):
                self._validate_value(
                    item_schema,
                    item,
                    f"{field_path}[{index}]",
                )

        elif expected_type == "string":
            minimum = schema.get("minLength")
            maximum = schema.get("maxLength")

            if minimum is not None and len(value) < minimum:
                raise ToolInputValidationError(
                    f"Argument '{field_path}' is too short."
                )

            if maximum is not None and len(value) > maximum:
                raise ToolInputValidationError(
                    f"Argument '{field_path}' is too long."
                )

            pattern = schema.get("pattern")

            if pattern is not None and re.search(pattern, value) is None:
                raise ToolInputValidationError(
                    f"Argument '{field_path}' has an invalid format."
                )

        elif expected_type in {"integer", "number"}:
            minimum = schema.get("minimum")
            maximum = schema.get("maximum")

            if minimum is not None and value < minimum:
                raise ToolInputValidationError(
                    f"Argument '{field_path}' is below the minimum."
                )

            if maximum is not None and value > maximum:
                raise ToolInputValidationError(
                    f"Argument '{field_path}' exceeds the maximum."
                )

        enum_values = schema.get("enum")

        if enum_values is not None and value not in enum_values:
            raise ToolInputValidationError(
                f"Argument '{field_path}' has an unsupported value."
            )

    def _validate_arguments(
        self,
        schema: dict[str, Any],
        arguments: dict[str, Any],
    ) -> None:
        self._validate_schema_definition(schema)

        if not isinstance(arguments, dict):
            raise ToolInputValidationError(
                "Tool arguments must be a JSON object."
            )

        self._validate_value(
            schema,
            arguments,
            "arguments",
        )

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> ToolExecutionResult:
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError("Tool name must be a non-empty string.")

        try:
            tool = self.registry.get(tool_name)
        except ToolNotFoundError:
            return ToolExecutionResult(
                success=False,
                tool_name=tool_name,
                error="Tool not found or disabled.",
                error_type="ToolNotFoundError",
            )

        try:
            self._validate_arguments(tool.input_schema, arguments)
        except ToolInputValidationError as exc:
            return ToolExecutionResult(
                success=False,
                tool_name=tool_name,
                error=str(exc),
                error_type="ToolInputValidationError",
            )

        start_time = time.perf_counter()

        try:
            output = tool.handler(**arguments)

            return ToolExecutionResult(
                success=True,
                tool_name=tool_name,
                output=output,
                execution_time_ms=(
                    time.perf_counter() - start_time
                ) * 1000,
            )

        except Exception as exc:
            return ToolExecutionResult(
                success=False,
                tool_name=tool_name,
                error="Tool execution failed.",
                error_type=type(exc).__name__,
                execution_time_ms=(
                    time.perf_counter() - start_time
                ) * 1000,
            )
