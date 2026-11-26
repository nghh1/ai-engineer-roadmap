from copy import deepcopy
class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(deepcopy(kwargs))
        return self.responses.pop(0)

class FakeChat:
    def __init__(self, responses):
        self.completions = FakeCompletions(responses)

class FakeClient:
    def __init__(self, responses):
        self.chat = FakeChat(responses)

from types import SimpleNamespace
def make_response(content=None, tool_calls=None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    role="assistant",
                    content=content,
                    tool_calls=tool_calls
                )
            )
        ]
    )

from src.assistant import run_customer_support_assistant
from test_executor import FakeToolCall
import pytest

def test_direct_text_response():
    response = make_response(content="Machine learning is")
    client = FakeClient([response])
    result = run_customer_support_assistant("What is machine learning?", client, "test-model")
    assert result == "Machine learning is"
    assert len(client.chat.completions.calls)==1

def test_tool_call_and_final_answer():
    tool_call = FakeToolCall(type="function", name="get_customer", 
                             arguments='{"customer_id": "C001"}')
    tool_propose_response = make_response(tool_calls=[tool_call])
    final_answer = make_response(content="Customer C001 has a suspended pro plan.")
    client = FakeClient([tool_propose_response, 
                         final_answer])
    result = run_customer_support_assistant("What is the account status of customer C001?", client, "test-model")
    assert result == "Customer C001 has a suspended pro plan."
    assert len(client.chat.completions.calls)==2

def test_empty_request_test():
    client = FakeClient([])
    with pytest.raises(ValueError):
        run_customer_support_assistant("   ", client, "test_model")
    assert len(client.chat.completions.calls)==0

def test_conversation_history():
    tool_call = FakeToolCall(type="function", name="get_customer", 
                             arguments='{"customer_id": "C001"}')
    tool_propose_response = make_response(tool_calls=[tool_call])
    final_answer = make_response(content="Customer C001 has a suspended pro plan.")
    client = FakeClient([tool_propose_response, final_answer])
    response_with_tool_result = run_customer_support_assistant("What is the account status of customer C001?", client, "test-model")
    assert response_with_tool_result == "Customer C001 has a suspended pro plan."
    assert len(client.chat.completions.calls)==2 # two model api calls in run logic
    messages_history = client.chat.completions.calls[1]["messages"]
    assert len(messages_history)==3
    assert messages_history[0]["role"]=="user" # message_history[1] is artificial tool call suggestion response
    assert messages_history[2]["role"]=="tool"