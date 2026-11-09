from dotenv import load_dotenv
from src.client import create_client
from src.analyser import analyse_tickets
from src.schemas import TicketBatchSummary

MODEL_NAME = "openai/gpt-oss-20b"

def main():
    load_dotenv(".env")
    client = create_client()
    tickets = [
        "I was charged twice for my subscription.", 
        "I cannot log in after resetting my password.", 
        "Could you add dark mode to the dashboard?", 
        "Your server returns a 500 error every time.", 
        "I need to update the email address on my account."
    ]
    analyses = analyse_tickets(tickets, client, MODEL_NAME)
    for analysis in analyses:
        print(analysis.model_dump())
    high_urgency = sum(analysis.urgency=="high" for analysis in analyses)
    requires_human = sum(analysis.requires_human for analysis in analyses)
    batchSummary = TicketBatchSummary(total=len(analyses), 
                                      high_urgency=high_urgency, 
                                      requires_human=requires_human)
    print(f"High urgency: {batchSummary.high_urgency}")
    print(f"Requires human: {batchSummary.requires_human}")

if __name__ == "__main__":
    main()