
from pydantic import ValidationError
from src.schemas import ReviewAnalysis

invalid_data = {
    "sentiment": "excellent",
    "rating": 7,
    "topics": ["battery"],
    "summary": "Invalid test response"
}

MAX_RETRIES = 3

for attempt in range(1, MAX_RETRIES + 1):
    try:
        result = ReviewAnalysis.model_validate(invalid_data)
        print("Validation successful:", result.model_dump())
        break

    except ValidationError as error:
        print(f"Attempt {attempt}/{MAX_RETRIES} failed")
        print(error)

        if attempt == MAX_RETRIES:
            print("All retries exhausted.")
