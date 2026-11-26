from dotenv import load_dotenv
load_dotenv()

# Exercise 1: calculator tool
def calculate_total(price: float, quantity: int):
    if price < 0:
        raise ValueError("Price must be non-negative.")
    elif quantity<=0:
        raise ValueError("Quantity must be positive")
    return price * quantity

# Exercise 2: calculator tool schema
from openai.types.chat import ChatCompletionFunctionToolParam
TOOLS: list[ChatCompletionFunctionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "calculate_total", 
            "description": "Compute the total price when given the price per item and its quantity.", 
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
    }
]
print(TOOLS)

# Exercise 3: first tool request
from openai import OpenAI
import os
from typing import cast
from openai.types.chat import ChatCompletionMessageParam
import json
client = OpenAI(api_key=os.environ.get("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1")
input_list: list[ChatCompletionMessageParam] = [
            {
                "role": "user", 
                "content": "If each GPU hour costs $2.40, what will 13 hours cost?"
            }
        ]
response = client.chat.completions.create(model="openai/gpt-oss-20b", 
                                   messages=input_list, 
                                   tools=TOOLS,
                                   tool_choice="required"
                                )
tool_calls = response.choices[0].message.tool_calls
if tool_calls:
    for tool_call in tool_calls:
        print(tool_call.id)
        if tool_call.type=="function":
            print(tool_call.function.name)
            print(tool_call.function.arguments)

            # Exercise 4: execute the call
            arguments = json.loads(tool_call.function.arguments)
            tool_result = calculate_total(**arguments)
            print(tool_result)

# Exercise 5: complete the loop
def calculate_total_loop(request: str, client: OpenAI):
    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "user",
            "content": request
        }
    ]
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
        tools=TOOLS,
        tool_choice="auto"
    )
    reasoning_message = response.choices[0].message
    if not reasoning_message.tool_calls:
        return reasoning_message.content
    reasoning_message_param = cast(ChatCompletionMessageParam, reasoning_message)
    messages.append(reasoning_message_param)
    for tool_call in reasoning_message.tool_calls:
        if tool_call.type!="function":
            continue
        arguments = json.loads(tool_call.function.arguments)
        tool_result = calculate_total(**arguments)
        tool_result_message: ChatCompletionMessageParam = {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(tool_result),
        }
        messages.append(tool_result_message)
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=messages,
            tools=TOOLS, 
            tool_choice="none"
        )
        return response.choices[0].message.content
loop_result = calculate_total_loop("If each GPU hour costs $2.40, what will 13 hours cost?", client)
print(loop_result)

# Exercise 6: second tool
CUSTOMERS = {
    "C001": {
        "name": "May",
        "plan": "pro",
        "status": "suspended"
    }, 
    "C002": {
        "name": "John",
        "plan": "plus",
        "status": "active"
    },
    "C003": {
        "name": "Peter",
        "plan": "free",
        "status": "active"
    }
}
def get_customer(customer_id: str):
    profile = CUSTOMERS.get(customer_id)
    if profile is None:
        return {"error": f"customer {customer_id} not found."}
    return {"customer_id": customer_id, **profile}

# Exercise 7: tool selection
TOOLS.append(
    {
        "type": "function",
        "function": {
            "name": "get_customer",
            "description": "Get customer's profile through customer id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"}
                },
                "required": ["customer_id"],
                "additionalProperties": False
            }
        }
    }
)
input_texts = [
    "What is customer C002's account status?", 
    "What will 12 subscriptions cost if each costs $8.50?"
]
for text in input_texts:
    response = client.chat.completions.create(
        model = "openai/gpt-oss-20b",
        messages=[
            {
                "role": "user", 
                "content": text
            }
        ],
        tools=TOOLS,
        tool_choice="auto"
    )
    tool_calls = response.choices[0].message.tool_calls
    if tool_calls:
        tool_call = tool_calls[0]
        if tool_call.type == "function":
            print(tool_call.function.name)

# Exercise 8: no tool needed
text = "What is the difference between machine learning and deep learning?"
response = client.chat.completions.create(
    model = "openai/gpt-oss-20b",
    messages = [
        {
            "role": "user",
            "content": text
        }
    ],
    tools=TOOLS,
    tool_choice="auto"
)
# In reasoning attribute, model mentioned function calls are not required
print(response.choices[0].message) 

# Exercise 9: tool registry
from openai.types.chat import ChatCompletionMessageToolCallUnion
TOOL_REGISTRY = {
    "calculate_total": calculate_total,
    "get_customer": get_customer
}
class ToolExecutionError(RuntimeError):
    def __init__(self, message):
        super().__init__(message)

def execute_tool_call(tool_call: ChatCompletionMessageToolCallUnion):
    if tool_call.type=="function":
        function = TOOL_REGISTRY.get(tool_call.function.name)
        if function is None:
            raise ValueError(f"Unknown tool: {tool_call.function.name}")
        try:
            arguments = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError as e:
            raise ValueError("Invalid JSON tool arguments.") from e
        try:
            tool_result = function(**arguments)
            return tool_result
        except (TypeError, ValueError) as e:
            raise ToolExecutionError(f"Tool {function} failed.") from e
