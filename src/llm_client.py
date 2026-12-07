
import json
import time

from groq import (
    Groq,
    RateLimitError,
    APIConnectionError,
    APIStatusError,
)

from pydantic import ValidationError

from src.config import (
    GROQ_API_KEY,
    MODEL_A,
    TEMPERATURE,
    MAX_COMPLETION_TOKENS,
    MAX_RETRIES,
)

from src.schemas import ReviewAnalysis

client = Groq(api_key=GROQ_API_KEY)


def generate_response(review, system_prompt, model=None):

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            response = client.chat.completions.create(
                model=model or MODEL_A,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                        + "\nReturn only valid JSON with these fields: "
                        "sentiment, rating, topics, summary."
                    },
                    {
                        "role": "user",
                        "content": review,
                    },
                ],
                temperature=TEMPERATURE,
                max_completion_tokens=MAX_COMPLETION_TOKENS,
                response_format={"type": "json_object"},
            )

            content = response.choices[0].message.content

            parsed_json = json.loads(content)

            validated_result = ReviewAnalysis.model_validate(parsed_json)

            return {
                "data": validated_result.model_dump(),
                "model": response.model,
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
                "attempts": attempt,
            }

        except (json.JSONDecodeError, ValidationError) as error:

            last_error = error

            print(
                f"Attempt {attempt}/{MAX_RETRIES} failed: {error}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(2 ** (attempt - 1))

        except (RateLimitError, APIConnectionError, APIStatusError):
            raise

    raise ValueError(
        f"LLM failed to produce valid structured output "
        f"after {MAX_RETRIES} attempts: {last_error}"
    )
