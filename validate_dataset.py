
import pandas as pd

# Dataset paths
development_path = "data/reviews.csv"
test_path = "data/test_reviews.csv"

# Required columns
required_columns = [
    "review_id",
    "review_text",
    "sentiment",
    "rating",
    "topics"
]

# Allowed labels
allowed_sentiments = [
    "positive",
    "negative",
    "neutral",
    "mixed"
]


def validate_dataset(file_path):

    print(f"\nValidating: {file_path}")

    df = pd.read_csv(file_path)

    # Check required columns
    assert list(df.columns) == required_columns, (
        "Incorrect column names or order"
    )

    # Check missing values
    assert not df.isnull().any().any(), (
        "Missing values found"
    )

    # Check duplicate IDs
    assert df["review_id"].is_unique, (
        "Duplicate review IDs found"
    )

    # Check empty review text
    assert df["review_text"].str.strip().ne("").all(), (
        "Empty reviews found"
    )

    # Check sentiment labels
    assert df["sentiment"].isin(
        allowed_sentiments
    ).all(), "Invalid sentiment labels"

    # Check rating range
    assert df["rating"].between(1, 5).all(), (
        "Invalid rating values"
    )

    # Check topics
    assert df["topics"].str.strip().ne("").all(), (
        "Empty topics found"
    )

    print("Validation successful!")
    print("Total reviews:", len(df))
    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())

    return df


# Validate both datasets
development = validate_dataset(development_path)
test = validate_dataset(test_path)

# Ensure development and test data do not overlap
assert set(development["review_id"]).isdisjoint(
    set(test["review_id"])
), "Overlapping review IDs found"

assert set(development["review_text"]).isdisjoint(
    set(test["review_text"])
), "Overlapping review text found"

print("\nBoth datasets passed validation!")
