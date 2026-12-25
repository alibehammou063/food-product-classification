
from pathlib import Path
from collections import Counter

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "raw" / "openfoodfacts_sample.csv"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)


def split_tags(value):
    """Extract individual category tags from a product."""

    if pd.isna(value):
        return []

    return [
        tag.strip().lower()
        for tag in str(value).split(",")
        if tag.strip()
    ]


def main():

    df = pd.read_csv(
        DATA_FILE,
        encoding="utf-8",
        low_memory=False
    )

    if "categories_tags" not in df.columns:
        raise ValueError("categories_tags column not found.")

    counter = Counter()

    for value in df["categories_tags"]:
        tags = split_tags(value)

        # Exclude undefined and empty labels from
        # the category frequency analysis.
        tags = [
            tag for tag in tags
            if tag not in ["en:undefined", "undefined"]
        ]

        counter.update(tags)

    result = pd.DataFrame(
        counter.most_common(),
        columns=["category_tag", "product_occurrences"]
    )

    result.to_csv(
        REPORT_DIR / "category_tag_frequency.csv",
        index=False
    )

    print("\n========== CATEGORY TAG AUDIT ==========")

    print("Total distinct tags:", len(counter))

    print("\nTop 40 category tags:")

    print(result.head(40).to_string(index=False))

    print("\nCategory audit saved successfully.")


if __name__ == "__main__":
    main()
