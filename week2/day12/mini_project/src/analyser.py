from src.schemas import TicketAnalysis
import json
from src.exceptions import TicketAnalysisError
from pydantic import ValidationError

def validate_ticket_text(text: str) -> str:
    text = text.strip()
    if not text:
        raise ValueError("Ticket text cannot be empty.")
    return text

def analyse_ticket(input_text: str, client, model_name: str) -> TicketAnalysis:
    cleaned = validate_ticket_text(input_text)
    schema = TicketAnalysis.model_json_schema()
    try:
        response = client.responses.create(
            model=model_name,
            instructions = (
                "Analyse the support ticket. "
                "Classify it using the provided schema. "
                "Keep the summary concise."
            ),
            input = cleaned,
            text = {
                "format": {
                    "type": "json_schema", 
                    "name": "ticket-analysis", 
                    "schema": schema
                }
            }
        )
        data = json.loads(response.output_text)
        return TicketAnalysis.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise TicketAnalysisError("Failed to parse ticket analysis.") from exc

def analyse_tickets(texts: list[str], client, model_name: str) -> list[TicketAnalysis]:
    return [analyse_ticket(text, client, model_name) for text in texts]