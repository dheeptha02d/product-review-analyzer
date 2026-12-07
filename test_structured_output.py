
from src.llm_client import generate_response
from src.prompts import load_system_prompt

review = """
The phone has excellent battery life and a beautiful display.
However, the camera quality is disappointing.
"""

prompt = load_system_prompt("v2")

result = generate_response(review, prompt)

print("\nValidated LLM Output:")
print(result["data"])

print("\nModel:", result["model"])
print("Prompt tokens:", result["prompt_tokens"])
print("Completion tokens:", result["completion_tokens"])
print("Total tokens:", result["total_tokens"])
print("Attempts:", result["attempts"])