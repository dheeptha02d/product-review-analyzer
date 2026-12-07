
from groq import Groq

from src.config import (
    GROQ_API_KEY,
    MODEL_A,
    TEMPERATURE,
    MAX_COMPLETION_TOKENS
)

# Initialize Groq client
client = Groq(api_key=GROQ_API_KEY)


def generate_response(review):

    response = client.chat.completions.create(

        model=MODEL_A,

        messages=[
            {
                "role": "system",
                "content": (
                    "You are a product review analysis assistant. "
                    "Analyze customer reviews accurately."
                )
            },
            {
                "role": "user",
                "content": review
            }
        ],

        temperature=TEMPERATURE,

        max_completion_tokens=MAX_COMPLETION_TOKENS
    )

    return {
        "content": response.choices[0].message.content,
        "model": response.model,
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens
    }
