
import random
import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
from openfoodfacts import ProductDataset


# Reproducible sampling configuration
RANDOM_SEED = 42
SAMPLE_SIZE = 30_000

random.seed(RANDOM_SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RAW_DIR / "openfoodfacts_sample.csv"
MANIFEST_FILE = RAW_DIR / "dataset_manifest.json"


# Fields retained from the original database
FIELDS = [
    "code",
    "product_name",
    "product_name_en",
    "product_name_fr",
    "ingredients_text",
    "ingredients_text_en",
    "ingredients_text_fr",
    "categories",
    "categories_tags",
    "categories_hierarchy",
    "categories_lc",
    "countries_tags",
    "energy-kcal_100g",
    "energy-kj_100g",
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "salt_100g",
    "sodium_100g",
]

def has_category(product):
    """Check whether a product has usable category information."""

    categories = product.get("categories_tags")
    original = product.get("categories")

    return bool(
        (categories and str(categories).strip())
        or (original and str(original).strip())
    )


def main():
    print("Connecting to Open Food Facts dataset...")

    dataset = ProductDataset(dataset_type="csv")

    reservoir = []
    eligible_count = 0

    for product in dataset:

        if not has_category(product):
            continue

        eligible_count += 1

        record = {
            field: product.get(field)
            for field in FIELDS
            if field in product
        }

        if len(reservoir) < SAMPLE_SIZE:
            reservoir.append(record)

        else:
            position = random.randrange(eligible_count)

            if position < SAMPLE_SIZE:
                reservoir[position] = record

        if eligible_count % 100_000 == 0:
            print(
                f"Eligible products processed: "
                f"{eligible_count:,}"
            )

    if not reservoir:
        raise RuntimeError("No eligible products were found.")

    df = pd.DataFrame(reservoir)

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    manifest = {
        "source": "Open Food Facts",
        "dataset_type": "CSV",
        "extraction_date": datetime.now(
            timezone.utc
        ).isoformat(),
        "random_seed": RANDOM_SEED,
        "requested_sample_size": SAMPLE_SIZE,
        "actual_sample_size": len(df),
        "eligible_records_seen": eligible_count,
        "columns": list(df.columns),
        "sampling_method": "Reservoir sampling",
    }

    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4, ensure_ascii=False)

    print("\nDataset acquisition completed.")
    print(f"Sample size: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Saved to: {OUTPUT_FILE}")

    print("\nMissing values:")
    print(df.isna().sum().sort_values(ascending=False))


if __name__ == "__main__":
    main()
