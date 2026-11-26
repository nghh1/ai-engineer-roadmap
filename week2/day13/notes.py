# Custom simple tools/functions
def calculate_total(price: float, quantity: int) -> dict:
    # Treat model produced arguments as untrusted input, require input validation
    if price < 0:
        raise ValueError("price must be non-negative.")
    if quantity <= 0:
        raise ValueError("quantity must be positive.")
    return {
        "price": price,
        "quantity": quantity,
        "total": price * quantity
    }

CUSTOMERS = {
    "C001": {
        "name": "Alice",
        "plan": "pro",
        "status": "active"
    }, 
    "C002": {
        "name": "Bob",
        "plan": "free",
        "status": "suspended"
    }
}

def get_customer(customer_id: str) -> dict:
    customer = CUSTOMERS[customer_id]
    if customer is None:
        return {"error": "customer not found"}
    return {"customer_id": customer_id, **customer}

# Tool definitions show to LLM (LLM doesn't automatically know available tools/functions)
from openai.types.chat import ChatCompletionFunctionToolParam
TOOLS: list[ChatCompletionFunctionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "calculate_total",
            "description": ("Compute the total price when given the price per item and quantity"), 
            "parameters": {
                "type": "object", 
                "properties": {
                    "price": {"type": "number"}, 
                    "quantity": {"type": "integer"}
                }, 
                "required": ["price", "quantity"], 
                "additionalProperties": False
            }
        }
    }, 
    {
        "type": "function", 
        "function": {
            "name": "get_customer", 
            "description": ("Get customer name, plan, and status through customer id."), 
            "parameters": {
                "type": "object", 
                "properties": {"customer_id": {"type": "string"}}, 
                "required": ["customer_id"], 
                "additionalProperties": False
            }
        }
    }
]
"""
The schema describing available tools must tell the model about:
tool name, what it does, what arguments exist, argument types, and which are required.

Poor description is harder for the model to select the right tool.
"""

# Tool calling request
from dotenv import load_dotenv
from openai import OpenAI
import os 
load_dotenv(".env")
client = OpenAI(api_key=os.environ["GROQ_API_KEY"], 
                base_url="https://api.groq.com/openai/v1")
response = client.chat.completions.create(
    model="openai/gpt-oss-20b", 
    messages=[
        {
            "role": "user",
            "content": (
                "If one license costs $19.50, what is the cost for 7 licenses?"
            )
        }
    ],
    tools=TOOLS,
    tool_choice="auto"
)
message = response.choices[0].message
print(message.tool_calls)
"""
The LLM only proposes the appropriate function that the app should execute in the code. 
This separation is crucial for security and reliability.
"""

# Parse tool arguments
import json
if message.tool_calls:
    tool_call = message.tool_calls[0]
    if tool_call.type=="function":
        arguments = json.loads(tool_call.function.arguments)
        result = calculate_total(**arguments) # hardcode calculate_total() will be call

# Tool registry can control the application only invokes the specific tool requested
TOOL_REGISTRY = {
    "calculate_total": calculate_total, 
    "get_customer": get_customer
}

if message.tool_calls:
    tool_call = message.tool_calls[0]
    if tool_call.type=="function":
        try:
            arguments = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid tool arguments JSON.") from exc
        tool_name = tool_call.function.name
        tool_function = TOOL_REGISTRY.get(tool_name)
        if tool_function is None:
            raise ValueError(f"Unknown tool: {tool_name}")
        try:
            tool_result = tool_function(**arguments)
            print(tool_result)
        except (TypeError, ValueError) as exc:
            print(f"Tool calling failed: {exc}")
        else: 
            # Send tool call proposal message and tool result back to the LLM
            messages = []
            messages.append(message)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(tool_result)
                }
            )
            final_response = client.chat.completions.create(model="openai/gpt-oss-20b", 
                                                            messages=messages, 
                                                            tools=TOOLS)
            print(final_response.choices[0].message.content)

"""
Never trust model-selected actions blindly, because they doesn't mean the action is safe.
Approval gates can be used as a security boundary before action execution.
"""

# Multiple tools auto selection
query = "What plan is customer C001 on?"
response = client.chat.completions.create(model="openai/gpt-oss-20b", 
                                          messages=[
                                            {"role": "user", 
                                             "content": (query)
                                            }
                                          ], 
                                          tools=TOOLS, 
                                          tool_choice="auto")
print(response.choices[0].message.tool_calls)
query = "What is 6 licenses at $24.50 each?"
response = client.chat.completions.create(model="openai/gpt-oss-20b", 
                                          messages = [
                                              {
                                                  "role": "user",
                                                  "content": (query)
                                              }
                                          ],
                                          tools = TOOLS,
                                          tool_choice="auto")
print(response.choices[0].message.tool_calls)

"""
Tool selection is probabilistic, don't write unit tests that require model to pick 
exact same tool all the time.
Instead build unit tests for:
tool execution, tool dispatch, argument parsing, error handling, conversation construction.
While live model selection in real integration test/demo.
"""

# Tool execution helper (turn it from probabilistic to deterministic)
def execute_tool_call(tool_call, registry):
    name = tool_call.function.name
    function = registry.get(name)
    if function is None:
        raise ValueError(f"Unknown tool: {function}")
    arguments = json.loads(tool_call.function.arguments)
    tool_results = function(**arguments)
    return tool_results

# Tool errors
class ToolError(RuntimeError):
    def __init__(self, message):
        super.__init__(message)
        pass
class UnknownToolError(ToolError):
    pass
class InvalidJSONArgumentsError(ToolError):
    pass
class InvalidArguments(ToolError):
    # Arguments not fit into function/tool call
    pass
class ToolExecutionError(ToolError):
    pass