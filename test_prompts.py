
from src.llm_client import generate_response

from src.prompts import load_system_prompt


review = """
The headphones have excellent sound quality,
but the battery drains very quickly.
"""


# Load Prompt V1
prompt_v1 = load_system_prompt("v1")

# Load Prompt V2
prompt_v2 = load_system_prompt("v2")


print("\n========== PROMPT V1 ==========\n")

result_v1 = generate_response(
    review,
    prompt_v1
)

print(result_v1["content"])

print("\n========== PROMPT V2 ==========\n")

result_v2 = generate_response(
    review,
    prompt_v2
)

print(result_v2["content"])


print("\n========== TOKEN COMPARISON ==========\n")

print("V1 tokens:", result_v1["total_tokens"])
print("V2 tokens:", result_v2["total_tokens"])
