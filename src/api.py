from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.llm_client import generate_response
from src.prompts import load_system_prompt


app = FastAPI(
    title="Product Review Analyzer",
    description="Analyze product reviews using an LLM.",
    version="1.0.0"
)


class ReviewRequest(BaseModel):
    review: str = Field(min_length=5, max_length=5000)
    prompt_version: Literal["v1", "v2"] = "v2"


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/analyze")
def analyze_review(request: ReviewRequest):
    try:
        prompt = load_system_prompt(request.prompt_version)

        result = generate_response(
            request.review,
            prompt
        )

        return {
            "review": request.review,
            "analysis": result["data"],
            "model": result["model"],
            "attempts": result["attempts"],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["total_tokens"]
            }
        }

    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail="Review analysis failed. Please try again."
        ) from error