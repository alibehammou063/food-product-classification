
from pathlib import Path
from collections import Counter

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = ROOT / "data" / "raw" / "openfoodfacts_sample.csv"
LABELED_FILE = ROOT / "data" / "processed" / "food_products_labeled.csv"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)


def extract_tags(value):

    if pd.isna(value):
        return []

    return [
        tag.strip().lower()
        for tag in str(value).split(",")
        if tag.strip()
    ]


def main():

    raw = pd.read_csv(
        RAW_FILE,
        encoding="utf-8",
        low_memory=False
    )

    labeled = pd.read_csv(
        LABELED_FILE,
        encoding="utf-8",
        low_memory=False
    )

    # ==========================================
    # 1. Investigate Other foods
    # ==========================================

    other = labeled[
        labeled["food_category"] == "Other foods"
    ].copy()

    counter = Counter()

    for value in other["categories_tags"]:
        counter.update(extract_tags(value))

    frequency = pd.DataFrame(
        counter.most_common(),
        columns=["category_tag", "product_occurrences"]
    )

    frequency["percentage_of_other"] = (
        frequency["product_occurrences"]
        / len(other) * 100
    )

    frequency.to_csv(
        REPORT_DIR / "other_foods_tag_audit.csv",
        index=False
    )

    print("\n========== OTHER FOODS AUDIT ==========")
    print("Products:", len(other))

    print("\nTop 50 original category tags:")

    print(frequency.head(50).to_string(index=False))

    # ==========================================
    # 2. Inspect products matching multiple
    #    broad category families
    # ==========================================

    audit = pd.read_csv(
        REPORT_DIR / "category_mapping_audit.csv",
        encoding="utf-8"
    )

    ambiguous = audit[
        audit["number_of_matching_families"] > 1
    ].copy()

    ambiguous.to_csv(
        REPORT_DIR / "overlapping_categories.csv",
        index=False
    )

    print("\n========== CATEGORY OVERLAP AUDIT ==========")
    print("Overlapping products:", len(ambiguous))

    print("\nFirst 30 examples:")

    print(
        ambiguous[
            [
                "product_name",
                "categories_tags",
                "matching_families",
                "food_category"
            ]
        ].head(30).to_string(index=False)
    )

    # ==========================================
    # 3. Identify products with generic or
    #    potentially non-food category tags
    # ==========================================

    suspicious_keywords = [
        "supplement",
        "pet-food",
        "animal",
        "cosmetic",
        "hygiene",
        "cleaning",
        "non-food",
        "nonfood",
        "undefined",
    ]

    rows = []

    for _, row in labeled.iterrows():

        tags = extract_tags(row["categories_tags"])

        matched = [
            tag for tag in tags
            if any(word in tag for word in suspicious_keywords)
        ]

        if matched:

            rows.append({
                "product_name": row.get("product_name"),
                "categories_tags": row.get("categories_tags"),
                "food_category": row["food_category"],
                "suspicious_tags": "|".join(matched)
            })

    suspicious_df = pd.DataFrame(rows)

    suspicious_df.to_csv(
        REPORT_DIR / "potential_nonfood_products.csv",
        index=False
    )

    print("\nPotential non-food or problematic records:")
    print(len(suspicious_df))

    print("\nAudit completed.")
    print("Reports saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()
