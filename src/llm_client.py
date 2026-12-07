
from groq import (
    Groq,
    RateLimitError,
    APIConnectionError,
    APIStatusError
)

from src.config import (
    GROQ_API_KEY,
    MODEL_A,
    TEMPERATURE,
    MAX_COMPLETION_TOKENS
)


client = Groq(api_key=GROQ_API_KEY)


def generate_response(review, system_prompt):

    try:

        response = client.chat.completions.create(

            model=MODEL_A,

            messages=[
                {
                    "role": "system",
                    "content": system_prompt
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

    except RateLimitError:
        print("Rate limit exceeded.")
        raise

    except APIConnectionError:
        print("Could not connect to Groq API.")
        raise

    except APIStatusError as error:
        print("Groq API error:", error.status_code)
        raise
