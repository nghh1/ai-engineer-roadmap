from dotenv import load_dotenv
from src.client import create_client
from src.assistant import run_customer_support_assistant

MODEL_NAME = "openai/gpt-oss-20b"

requests = [
    "What is customer C001's account status?",
    "What is the status of order 0101?",
    f"What would a 25% refund be on an order worth $80?",
    "What is the difference between AI and ML?"
]
def main():
    load_dotenv(".env")
    client = create_client()
    for request in requests:
        final_response = run_customer_support_assistant(request, client, MODEL_NAME)
        print(final_response)
if __name__=="__main__":
    main()