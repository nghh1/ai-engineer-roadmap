import json
from src.exceptions import ToolExecutionError
from src.tools import get_customer, get_order, calculate_refund_estimate

TOOL_REGISTRY = {
    "get_customer": get_customer,
    "get_order": get_order,
    "calculate_refund_estimate": calculate_refund_estimate
}

def execute_tool_call(tool_call):
    if tool_call.type!="function":
        raise ValueError("unsupport tool call type.")
    tool_name = tool_call.function.name
    tool_function = TOOL_REGISTRY.get(tool_name)
    if tool_function is None:
        raise ValueError(f"Unknown tool: {tool_name}")
    try:
        arguments = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError as e:
        raise ValueError("Bad JSON arguments.") from e
    try:
        tool_result = tool_function(**arguments)
        return tool_result
    except (TypeError, ValueError) as e:
        raise ToolExecutionError(f"Tool {tool_name} failed.") from e
