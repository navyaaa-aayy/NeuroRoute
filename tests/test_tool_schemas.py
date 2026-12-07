
import pytest
from pydantic import ValidationError

from backend.schemas.tool import (
    ToolExecutionRequest,
    ToolExecutionResponse,
)


def test_valid_tool_execution_request():
    request = ToolExecutionRequest(
        tool_name="python_executor",
        arguments={"code": "print(1 + 1)"},
    )

    assert request.tool_name == "python_executor"
    assert request.arguments["code"] == "print(1 + 1)"


def test_tool_name_is_trimmed():
    request = ToolExecutionRequest(
        tool_name=" python_executor ",
        arguments={},
    )

    assert request.tool_name == "python_executor"


def test_empty_tool_name_is_rejected():
    with pytest.raises(ValidationError):
        ToolExecutionRequest(tool_name="   ")


def test_missing_tool_name_is_rejected():
    with pytest.raises(ValidationError):
        ToolExecutionRequest(arguments={})


def test_extra_request_fields_are_rejected():
    with pytest.raises(ValidationError):
        ToolExecutionRequest(
            tool_name="python_executor",
            arguments={},
            unexpected="value",
        )


def test_arguments_default_to_empty_dictionary():
    request = ToolExecutionRequest(tool_name="python_executor")

    assert request.arguments == {}


def test_tool_execution_response():
    response = ToolExecutionResponse(
        success=True,
        tool_name="python_executor",
        output={"output": "2\n"},
        execution_time_ms=12.5,
    )

    assert response.success is True
    assert response.tool_name == "python_executor"
    assert response.execution_time_ms == 12.5


def test_negative_execution_time_is_rejected():
    with pytest.raises(ValidationError):
        ToolExecutionResponse(
            success=True,
            tool_name="python_executor",
            execution_time_ms=-1,
        )
