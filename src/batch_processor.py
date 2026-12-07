
import pandas as pd
from pathlib import Path
import time
from src.llm_client import generate_response
from src.prompts import load_system_prompt


def process_reviews(input_file, output_file, prompt_version="v2", model=None):
    input_path = Path(input_file)
    output_path = Path(output_file)

    df = pd.read_csv(input_path)

    # Validate required column
    if "review_text" not in df.columns:
        raise ValueError("CSV must contain a 'review_text' column")

    prompt = load_system_prompt(prompt_version)

    results = []
    total = len(df)

    for index, row in df.iterrows():

        review = str(row["review_text"])

        print(f"Processing review {index + 1}/{total}")

        try:
            start_time = time.perf_counter()

            result = generate_response(review, prompt, model=model)

            latency = time.perf_counter() - start_time

            results.append({
                "review_id": row["review_id"],
                "review": review,
                "actual_sentiment": row["sentiment"],
                "predicted_sentiment": result["data"]["sentiment"],
                "predicted_rating": result["data"]["rating"],
                "predicted_topics": ", ".join(result["data"]["topics"]),
                "summary": result["data"]["summary"],
                "status": "success",
                "attempts": result["attempts"],
                "latency_seconds": latency,
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["total_tokens"],
            })

        except Exception as error:

            print(f"Failed to process review {index + 1}: {error}")

            results.append({
                "review_id": row["review_id"],
                "review": review,
                "actual_sentiment": row["sentiment"],
                "predicted_sentiment": None,
                "predicted_rating": None,
                "predicted_topics": None,
                "summary": None,
                "status": "failed",
                "attempts": None,
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False)

    successful = sum(r["status"] == "success" for r in results)
    failed = total - successful

    print("\nBatch processing completed!")
    print(f"Total reviews: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Output saved to: {output_path}")

    return results_df
