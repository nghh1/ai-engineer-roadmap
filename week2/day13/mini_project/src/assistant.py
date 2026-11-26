import json
from openai.types.chat import ChatCompletionMessageParam
from src.tool_schemas import TOOLS
from src.executor import execute_tool_call
from typing import cast

def run_customer_support_assistant(request: str, client, model: str) -> str:
    request = request.strip()
    if not request:
        raise ValueError("Request cannot be empty.")
    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "user", 
            "content": request 
        }
    ]
    response = client.chat.completions.create(
        model=model,
        messages=messages, 
        tools=TOOLS, 
        tool_choice="auto"
    )
    message = response.choices[0].message
    if not message.tool_calls:
        return message.content or ""
    messages.append(cast(ChatCompletionMessageParam, message))
    for tool_call in message.tool_calls:
        if tool_call.type!="function":
            continue
        tool_result = execute_tool_call(tool_call)
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id, 
                "content": json.dumps(tool_result)
            }
        )
    final_response = client.chat.completions.create(
        model= model,
        messages= messages,
        tools=TOOLS,
        tool_choice="none"
    )
    return final_response.choices[0].message.content or ""
