
from src.schemas import ReviewAnalysis

sample = {
    "sentiment": "positive",
    "rating": 5,
    "topics": ["battery", "performance"],
    "summary": "The customer is happy with the product."
}

result = ReviewAnalysis(**sample)

print("Schema validation successful!")
print(result)
print(result.model_dump())
