from src.schemas import TicketAnalysis
import pytest
from pydantic import ValidationError

def test_valid_ticket_analysis():
    analysis = TicketAnalysis(
        category="billing",
        urgency="high",
        summary="Duplicate charge.",
        requires_human=True
    )
    assert analysis.category=="billing"

def test_invalid_ticket_category():
    with pytest.raises(ValidationError):
        TicketAnalysis(
            category="banana", 
            urgency="high", 
            summary="...", 
            requires_human=True
        )

def test_invalid_urgency():
    with pytest.raises(ValidationError):
        TicketAnalysis(
            category="billing", 
            urgency="extreme", 
            summary="...", 
            requires_human=True
        )