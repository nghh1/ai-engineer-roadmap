class FakeResponse:
    def __init__(self, output_text: str):
        self.output_text = output_text

class FakeResponses:
    def __init__(self, output_text: str):
        self.output_text = output_text
        self.last_kwargs = None
    
    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return FakeResponse(self.output_text)

class FakeClient:
    def __init__(self, output_text: str):
        self.responses = FakeResponses(output_text)

FAKE_OUTPUT = """
{
    "category": "billing",
    "urgency": "high",
    "summary": "Duplicate subscription charge.",
    "requires_human": true
}
"""

INVALID_OUTPUT = "This is definitely not JSON"
INVALID_SCHEMA_OUTPUT = """
{
    "category": "banana",
    "urgency": "emergency",
    "summary": "Duplicate subscription charge.",
    "requires_human": true
}
"""

from src.analyser import analyse_ticket
from src.schemas import TicketAnalysis
from src.exceptions import TicketAnalysisError
import pytest

def test_analyse_ticket_returns_model():
    client = FakeClient(FAKE_OUTPUT)
    result = analyse_ticket("I was charged twice.", client, "test-model")
    assert isinstance(result, TicketAnalysis)
    # Test valid response and verify API request arguments
    assert client.responses.last_kwargs["model"]=="test-model"
    assert client.responses.last_kwargs["input"]=="I was charged twice."
    assert client.responses.last_kwargs["text"]["format"]["type"]=="json_schema"
    
def test_invalid_json_raises_error():
    # Test invalid model output
    with pytest.raises(TicketAnalysisError):
        analyse_ticket("some ticket", FakeClient(INVALID_OUTPUT), "test-model")

def test_invalid_schema_raises_error():
    # Test invalid schema output (enum/value not valid)
    with pytest.raises(TicketAnalysisError):
        analyse_ticket("I was charged twice", FakeClient(INVALID_SCHEMA_OUTPUT), "test-model")
