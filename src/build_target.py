
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "raw" / "openfoodfacts_sample.csv"

PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# The order defines the precedence when multiple
# broad category families occur on one product.

CATEGORY_RULES = [
    (
        "Beverages",
        {
            "en:beverages",
            "en:beverages-and-beverages-preparations",
            "en:plant-based-beverages",
            "en:alcoholic-beverages",
            "en:non-alcoholic-beverages",
            "en:soft-drinks",
            "en:protein-shakes",
        }
    ),
    (
        "Dairy",
        {
            "en:dairies",
            "en:fermented-milk-products",
            "en:cheeses",
            "en:yogurts",
            "en:milk",
            "en:dairy-desserts",
            "en:fermented-dairy-desserts",
        }
    ),
    (
        "Meat & seafood",
        {
            "en:meats-and-their-products",
            "en:meats",
            "en:prepared-meats",
            "en:seafood",
            "en:fishes-and-their-products",
            "en:fishes",
            "en:fish",
        }
    ),
    (
        "Fruits & vegetables",
        {
            "en:fruits-and-vegetables-based-foods",
            "en:vegetables-based-foods",
            "en:fruit-based-foods-and-beverages",
            "en:fruit-based-foods",
            "en:vegetables",
            "en:fruits",
        }
    ),
    (
        "Snacks & sweets",
        {
            "en:snacks",
            "en:sweet-snacks",
            "en:confectioneries",
            "en:salty-snacks",
            "en:cocoa-and-its-products",
            "en:desserts",
            "en:frozen-desserts",
            "en:ice-creams-and-sorbets",
            "en:ice-creams",
            "en:biscuits-and-cakes",
            "en:biscuits-and-crackers",
            "en:biscuits",
            "en:protein-bars",
        }
    ),
    (
        "Cereals & bakery",
        {
            "en:cereals-and-potatoes",
            "en:cereals-and-their-products",
            "en:breads",
            "en:pastas",
            "en:rice",
            "en:potatoes-and-their-products",
        }
    ),
]

# Explicit non-food indicators.
# Do not use broad words such as "animal-fats":
# animal fats are legitimate edible products.

NON_FOOD_INDICATORS = [
    "non-food-products",
    "household-cleaning",
    "household-chemicals",
    "cleaning-products",
    "cleaning-supplies",
    "detergents",
    "cosmetics",
    "cosmetic-products",
    "pet-food",
    "open-pet-food-facts",
    "hygiene",
    "absorbent-hygiene",
]

SUPPLEMENT_INDICATORS = [
    "dietary-supplements",
    "bodybuilding-supplements",
    "vitamin-supplements",
    "mineral-supplements",
    "protein-powders",
    "protein-supplement",
    "bcaa",
]


def is_non_food(tags):
    """Identify products explicitly classified as non-food."""

    return any(
        indicator in tag
        for tag in tags
        for indicator in NON_FOOD_INDICATORS
    )



FOOD_PRODUCT_FORM_EXCEPTIONS = {
    "en:protein-bars",
    "en:protein-shakes",
    "en:spirulina",
}

def is_supplement_only(tags):
    """
    Exclude standalone supplements, but preserve
    recognizable packaged food and beverage products.
    """

    if tags.intersection(FOOD_PRODUCT_FORM_EXCEPTIONS):
        return False

    has_supplement = any(
        indicator in tag
        for tag in tags
        for indicator in SUPPLEMENT_INDICATORS
    )

    has_food_family = any(
        tags.intersection(keywords)
        for _, keywords in CATEGORY_RULES
    )

    return has_supplement and not has_food_family



def exclusion_reason(tags):

    if is_non_food(tags):
        return "Explicit non-food category"

    if is_supplement_only(tags):
        return "Standalone dietary supplement"

    return None



def extract_tags(value):
    """Convert category tags into a normalized set."""

    if pd.isna(value):
        return set()

    return {
        tag.strip().lower()
        for tag in str(value).split(",")
        if tag.strip()
    }


def assign_category(tags):
    """
    Assign exactly one broad category.

    The first matching category in CATEGORY_RULES
    determines the target label.
    """

    if not tags or tags == {"en:undefined"}:
        return None

    for category, keywords in CATEGORY_RULES:

        if tags.intersection(keywords):
            return category

    # Remaining products with usable category tags.
    return "Other foods"


def matching_categories(tags):
    """Return all matching families for auditing."""

    return [
        category
        for category, keywords in CATEGORY_RULES
        if tags.intersection(keywords)
    ]


def main():

    print("Loading original dataset...")

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8",
        low_memory=False
    )

    if "categories_tags" not in df.columns:
        raise ValueError("Missing categories_tags column.")

    # Parse original category information.
    tag_sets = df["categories_tags"].apply(extract_tags)

    # Generate the target.
    
# Identify products that should not enter the
# conventional packaged-food classification task.

    df["exclusion_reason"] = tag_sets.apply(exclusion_reason)

    df["food_category"] = tag_sets.apply(assign_category)

# Remove excluded products from the target.
    df.loc[
    df["exclusion_reason"].notna(),
    "food_category"
] = None


    # Record all matching families to analyze overlaps.
    df["matched_category_families"] = tag_sets.apply(
        matching_categories
    ).apply(lambda x: "|".join(x))

    # Keep only products with a valid target.
    labeled = df[
        df["food_category"].notna()
    ].copy()

    # ==========================================
    # 1. Class distribution
    # ==========================================

    distribution = (
        labeled["food_category"]
        .value_counts()
        .rename_axis("food_category")
        .reset_index(name="product_count")
    )

    distribution["percentage"] = (
        distribution["product_count"]
        / len(labeled) * 100
    )

    distribution.to_csv(
        REPORT_DIR / "target_distribution.csv",
        index=False
    )

    # ==========================================
    # 2. Ambiguous category analysis
    # ==========================================

    overlap_report = pd.DataFrame({
        "product_name": df["product_name"],
        "categories_tags": df["categories_tags"],
        "matching_families": df["matched_category_families"],
        "food_category": df["food_category"],
    })

    overlap_report["number_of_matching_families"] = (
        overlap_report["matching_families"]
        .apply(lambda x: len(x.split("|")) if x else 0)
    )

    overlap_report.to_csv(
        REPORT_DIR / "category_mapping_audit.csv",
        index=False
    )

    # Export excluded records for transparency.

    excluded = df[
    df["exclusion_reason"].notna()
].copy()

    excluded.to_csv(
    REPORT_DIR / "excluded_products_audit.csv",
    index=False,
    encoding="utf-8"
)

    # ==========================================
    # 3. Save labeled dataset
    # ==========================================

    output_file = (
        PROCESSED_DIR / "food_products_labeled.csv"
    )

    labeled.to_csv(
        output_file,
        index=False,
        encoding="utf-8"
    )

    # ==========================================
    # 4. Summary
    # ==========================================

    print("\n========== TARGET DEFINITION RESULTS ==========")

    print("Original products:", len(df))
    print("Labeled products:", len(labeled))
    print("Excluded products:", len(df) - len(labeled))

    print("\nClass distribution:")

    print(
        distribution.to_string(index=False)
    )

    print("\nProducts matching multiple category families:")

    print(
        (
            overlap_report[
                "number_of_matching_families"
            ] > 1
        ).sum()
    )

    print("\nSaved labeled dataset:", output_file)
    print("Target reports saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()
