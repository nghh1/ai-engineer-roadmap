class FakeFunction:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments
class FakeToolCall:
    def __init__(self, type, name, arguments, call_id="call-1"):
        self.type = type
        self.id = call_id
        self.function = FakeFunction(name, arguments)

from src.executor import execute_tool_call
import pytest
from src.exceptions import ToolExecutionError
import json

def test_valid_function_tool():
    tool_call = FakeToolCall("function", "calculate_refund_estimate", 
                             '{"amount": 100.0, "percent": 25.0}')
    result = execute_tool_call(tool_call)
    assert result

def test_invalid_custom_tool():
    with pytest.raises(ValueError):
        tool_call = FakeToolCall("custom", "calculate_refund_estimate", 
                                '{"amount": 100.0, "percent": 25.0}')
        result = execute_tool_call(tool_call)
        assert result

def test_unknown_tool():
    with pytest.raises(ValueError):
        tool_call = FakeToolCall("function", "get_plan_tier", '{"customer_id", "C001"}')
        result = execute_tool_call(tool_call)
        assert result

def test_bad_JSON_arguements():
    with pytest.raises(ValueError):
        tool_call = FakeToolCall("function", "calculate_refund_estimate", 
                                 '{"amount": 100, ')
        result = execute_tool_call(tool_call)
        assert result

def test_invalid_business_arguments():
    with pytest.raises(ToolExecutionError):
        tool_call = FakeToolCall("function", "calculate_refund_estimate", 
                                 json.dumps({"amount": 100, "percent": 125.0}))
        result = execute_tool_call(tool_call)
        assert result