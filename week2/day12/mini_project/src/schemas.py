from typing import Literal
from pydantic import BaseModel

class TicketAnalysis(BaseModel):
    category: Literal["billing", "technical", "account", "feature_request", "other"]
    urgency: Literal["low", "medium", "high"]
    summary: str
    requires_human: bool

class TicketBatchSummary(BaseModel):
    total: int
    high_urgency: int
    requires_human: int