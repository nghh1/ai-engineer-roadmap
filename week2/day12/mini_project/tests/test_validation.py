from src.analyser import validate_ticket_text
import pytest

def test_valid_text_is_cleaned():
    result = validate_ticket_text(" I was charged twice. ")
    assert result=="I was charged twice."

@pytest.mark.parametrize("text", ["", " ", "\n", "\t"])

def test_empty_text_rejection(text: str):
    with pytest.raises(ValueError):
        validate_ticket_text(text)