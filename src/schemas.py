
from pydantic import BaseModel, Field, field_validator
from typing import Literal, List


class ReviewAnalysis(BaseModel):
    sentiment: Literal["positive", "negative", "neutral", "mixed"]

    rating: int = Field(ge=1, le=5)

    topics: List[str]

    summary: str

    @field_validator("sentiment", mode="before")
    @classmethod
    def normalize_sentiment(cls, value):
        if isinstance(value, str):
            return value.strip().lower()
        return value
