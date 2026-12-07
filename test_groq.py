
from src.llm_client import generate_response


review = """
The headphones have excellent sound quality,
but the battery drains very quickly.
"""


print("Sending review to Groq...\n")

result = generate_response(review)

print("MODEL:", result["model"])

print("\nLLM RESPONSE:")
print(result["content"])

print("\nTOKEN USAGE:")
print("Input tokens:", result["prompt_tokens"])
print("Output tokens:", result["completion_tokens"])
print("Total tokens:", result["total_tokens"])
