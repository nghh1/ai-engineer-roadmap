import os
from openai import OpenAI

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

def create_client() -> OpenAI:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")
    return OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)