from openai import OpenAI 
from dotenv import load_dotenv
import os

load_dotenv(".env")

# Exercise 1: Groq request
client = OpenAI(api_key=os.environ.get("GROQ_API_KEY"), 
                base_url="https://api.groq.com/openai/v1")
response = client.responses.create(model="openai/gpt-oss-20b", 
                                   input="Explain vector embeddings in exactly two short sentences.")
print(response.output_text) # Shows the plain text output directly from response

# Exercise 2: Instructions
response1 = client.responses.create(model="openai/gpt-oss-20b", 
                                    input="What is retrieval augmented generation?")
response2 = client.responses.create(model="openai/gpt-oss-20b", 
                                    instructions=("You are an AI engineering tutor."
                                      "Explain concepts concisely to a junior engineer."), 
                                    input="What is retrieval augmented generation?")
print(f"response1: {response1.output_text}") 
print(f"response2: {response2.output_text}") 
"""
Without instruction, the response can be long and general.
The instruction provides a behavioural guidance that tends to make the answer 
more concise and targeted to a junior AI engineer.
"""

# Exercise 3: plain JSON prompting
import json
plainJSONresponse = client.responses.create(model="openai/gpt-oss-20b", 
                        instructions="Return JSON containing: category, urgency, and summary", 
                        input=("My account was charged twice this month, "
                        "and I need one of the payments refunded.")
                        )
print("Exercise 3")
print(plainJSONresponse.output_text)
try:
    pythonObj = json.loads(plainJSONresponse.output_text)
    print(pythonObj)
except json.JSONDecodeError:
    print("Plain prompting did not return valid JSON.")

# Exercise 4: Pydantic model, Python object and JSON schema representations
from pydantic import BaseModel
from typing import Literal
class TicketAnalysis(BaseModel):
    category: Literal["billing", "technical", "account", "feature_request", "other"]
    urgency: Literal["low", "medium", "high"]
    summary: str
    requires_human: bool
ticket = TicketAnalysis(
    category="billing",
    urgency="high",
    summary="Customer reports duplicated charge.",
    requires_human=True
)
print("Exercise 4")
print(ticket.model_dump()) # Python dictionary object representation
print(TicketAnalysis.model_json_schema()) # JSON Schema representation

# Exercise 5: Structured output
response = client.responses.create(model="openai/gpt-oss-20b", 
                                   instructions=("Analyse the support ticket."
                                                 "Return the structured analysis."), 
                                   input=("I reset my password twice, "
                                          "but I still cannot log in. "
                                          "I need access before an important "
                                          "meeting in one hour."), 
                                   text={
                                        "format":{
                                            "type": "json_schema", 
                                            "name": "ticket-analysis", 
                                            "schema": TicketAnalysis.model_json_schema()
                                        }
                                   })
data = json.loads(response.output_text)
analysis = TicketAnalysis.model_validate(data)
print("Exercise 5")
print(f"category: {analysis.category}\n"
      f"urgency: {analysis.urgency}\n"
      f"summary: {analysis.summary}\n"
      f"requires_human: {analysis.requires_human}")

# Exercise 6: Process multiple tickets
tickets = [
    "I was charged twice for my subscription.",
    "I forgot my password and cannot access my account.",
    "Could you add dark mode to the dashboard?",
    "Your server keeps returning a 500 error.",
    "I need to update my email address."
]
analyses: list[TicketAnalysis] = []
for ticket in tickets:
    response = client.responses.create(model="openai/gpt-oss-20b", 
                                    instructions=("Analyse the support ticket."
                                                    "Return the structured analysis."), 
                                        input=ticket, 
                                        text={
                                            "format":{
                                            "type": "json_schema",
                                            "name": "ticket-analysis",
                                            "schema": TicketAnalysis.model_json_schema()
                                            }
                                        }
                                    )
    analysis = TicketAnalysis.model_validate(json.loads(response.output_text))
    analyses.append(analysis)
high_urgency_count = sum(analysis.urgency=="high" for analysis in analyses)
human_count = sum(analysis.requires_human for analysis in analyses)
print("Exercise 6")
print(high_urgency_count, human_count)

# Exercise 7: Pydantic validation failure
from pydantic import ValidationError
try:
    TicketAnalysis(category="banana", 
                urgency="mega", 
                summary="Something happened.", 
                requires_human=True)
except ValidationError as e:
    print(f"Exercise 7\n{e}")

# Exercise 8: Input validation
def validate_ticket_text(text: str) -> str:
    text = text.strip()
    if not text:
        raise ValueError("Ticket text cannot be empty.")
    return text
assert validate_ticket_text(" I was charged twice. ")=="I was charged twice."
for v in ["", "  "]:
    try:
        check = validate_ticket_text(v)
        assert check==False
    except ValueError:
        pass

# Exercise 9: Secret isolation
print("Exercise 9")
print(bool(os.getenv("GROQ_API_KEY")))

# Exercise 10: Provider/client function
def create_client() -> OpenAI:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")
    return OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1"
    )