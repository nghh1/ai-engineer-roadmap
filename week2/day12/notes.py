import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
# LLM API call for a response
client = OpenAI(api_key=os.environ.get("GROQ_API_KEY"), 
                base_url="https://api.groq.com/openai/v1")

response = client.responses.create(model="openai/gpt-oss-20b", 
                                   input="Explain embeddings in a short sentence.")
print(response.output_text)

# Instruction vs input
response = client.responses.create(model="openai/gpt-oss-20b", 
                                   instructions=("You are a AI engineer tutor. " 
                                                 "Explain concepts to a junior engineer."), 
                                   input="What is semantic search?")
print(response.output_text)
"""
Instructions: a persistent guidance/context for request
Input: actual task/problem
"""

# JSON Object mode and JSON Schema Structured Outputs
"""
Json mode mainly guarantees valid JSON, while structured output constrains the response 
to a supplied schema on supported models
"""

# Build a Pydantic schema
from typing import Literal
from pydantic import BaseModel

class TicketAnalysis(BaseModel):
    category: Literal["billing", "technical", "account", "feature_request", "Other"]
    urgency: Literal["low", "medium", "high"]
    summary: str
    requires_human: bool
schema = TicketAnalysis.model_json_schema()
print(schema)
"""
A pydantic schema owns concepts such as `properties` (every field/property with its 
value, title and type), `required` (keys inside properties that must be provided), 
`title` (readable name of the schema), `type` (data type of the schema)

typing is used to build Pydantic model and .model_json_schema() generates JSON Schema.
"""

# A strict schema ensures all required fields are filled with correct types and 
# some fields are restricted to predefined enum values
import json
response = client.responses.create(model="openai/gpt-oss-20b", 
                                    instructions=(
                                        "Analyse the support ticket. "
                                        "Return only the structured analysis."
                                    ), 
                                    input="Laptop stopped charging after two years "
                                    "and I want to repair immediately.",
                                    text={
                                        "format":{
                                            "type": "json_schema",
                                            "name": "ticket-analysis",
                                            "schema": schema
                                        }
                                    }
                                )
data = json.loads(response.output_text)
analysis = TicketAnalysis.model_validate(data)
print(analysis)
"""
category='technical' urgency='high' summary='Laptop stopped charging after two years, needs immediate repair.' requires_human=True

Although Groq guarantees JSON Schema output, validate the output against Pydantic model 
ensures runtime type safety, data integrity and structure adherence.
"""

# Local validation prior model API call (e.g. reject empty string as model input)
def validate_ticket_text(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Ticket text cannot be empty.")
    return cleaned

# API errors vs application errors
"""
Application errors such as empty model input, invalid local arguments, unsupported 
value/enum in data.
API errors such as API key invalid, rate limit, network error, provider unavailable, 
model unsupported, invalid API request.
"""

# Provider abstraction (provider coupling/decoupling in architecture)
"""
Bad architecture: logic -> provider/model specific call
Good architecture: logic -> analyser function -> LLM client dependency -> provider
"""