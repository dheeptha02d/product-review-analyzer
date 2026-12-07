
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

LABELS = ["positive", "negative", "mixed", "neutral"]


def evaluate_predictions(input_file, output_dir="outputs"):

    df = pd.read_csv(input_file)

    required_columns = [
        "actual_sentiment",
        "predicted_sentiment",
        "status",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    total = len(df)

    # Evaluate only successfully processed reviews
    successful_df = df[df["status"] == "success"].copy()

    if successful_df.empty:
        raise ValueError("No successful predictions to evaluate.")

    y_true = successful_df["actual_sentiment"].str.lower().str.strip()
    y_pred = successful_df["predicted_sentiment"].str.lower().str.strip()

    # Validate sentiment labels
    if not y_true.isin(LABELS).all():
        raise ValueError("Invalid actual sentiment labels found.")

    if not y_pred.isin(LABELS).all():
        raise ValueError("Invalid predicted sentiment labels found.")

    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, labels=LABELS,
        average="macro", zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, labels=LABELS,
        average="macro", zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, labels=LABELS,
        average="macro", zero_division=0
    )

    matrix = confusion_matrix(
        y_true, y_pred, labels=LABELS
    )

    detailed_report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )

    # Build evaluation report
    report = {
        "total_reviews": total,
        "successful_reviews": len(successful_df),
        "failed_reviews": total - len(successful_df),
        "prediction_success_rate": len(successful_df) / total,
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1_score": f1,
        "classification_report": detailed_report,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": LABELS,
    }

    # Save evaluation results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with open(output_path / "evaluation_report.json", "w") as file:
        json.dump(report, file, indent=4)

    matrix_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS,
    )

    matrix_df.to_csv(output_path / "confusion_matrix.csv")

    # Display results
    print("\n===== LLM EVALUATION RESULTS =====")
    print(f"Total reviews: {total}")
    print(f"Successful: {len(successful_df)}")
    print(f"Failed: {total - len(successful_df)}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Macro Precision: {precision:.2%}")
    print(f"Macro Recall: {recall:.2%}")
    print(f"Macro F1-score: {f1:.2%}")

    print("\nDetailed Classification Report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=LABELS,
        zero_division=0,
    ))

    print("\nConfusion Matrix:")
    print(matrix_df)

    print("\nReports saved in:", output_path)

    return report
