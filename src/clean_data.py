
from pathlib import Path

import numpy as np
import pandas as pd
from src.validation import validate_measurements, add_indicators


# ==================================================
# Configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "processed"
    / "food_products_labeled.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "food_products_cleaned.csv"

RANDOM_SEED = 42

NUTRITION_COLUMNS = [
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "salt_100g",
    "sodium_100g",
]

# Physical bounds for nutrient quantities in g/100g.
NUTRIENT_UPPER_BOUND = 100.0

# Conservative energy bounds.
MAX_ENERGY_KCAL = 900.0
MAX_ENERGY_KJ = 900.0 * 4.184


# ==================================================
# 1. Load dataset
# ==================================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8",
        dtype={"code": "string"},
        low_memory=False
    )

    print("Original labeled dataset:", df.shape)

    return df


# ==================================================
# 2. Duplicate handling
# ==================================================

def remove_duplicates(df):

    print("\n========== DUPLICATE ANALYSIS ==========")

    before = len(df)

    if "code" in df.columns:

        df["code"] = (
            df["code"]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

        # Deduplicate only records with valid product codes.
        identified = df[df["code"].notna()]
        unidentified = df[df["code"].isna()]

        identified = identified.drop_duplicates(
            subset=["code"],
            keep="first"
        )

        # For unidentified products, remove only exact
        # duplicate records.
        unidentified = unidentified.drop_duplicates()

        df = pd.concat(
            [identified, unidentified],
            ignore_index=True
        )

    else:
        df = df.drop_duplicates()

    print("Products before:", before)
    print("Duplicates removed:", before - len(df))
    print("Products after:", len(df))

    return df.reset_index(drop=True)


# ==================================================
# 3. Numerical conversion
# ==================================================

def convert_numerical_columns(df):

    columns = NUTRITION_COLUMNS + [
        "energy-kcal_100g",
        "energy-kj_100g",
    ]

    for column in columns:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    return df


# ==================================================
# 4. Nutritional validation
# ==================================================

# ==================================================
# 5. Energy harmonization
# ==================================================


def harmonize_energy(df):
    """
    Harmonize energy into kcal/100g.

    When both valid measurements disagree materially,
    preserve the discrepancy and mark canonical energy
    as missing rather than arbitrarily selecting a value.
    """

    kcal = pd.to_numeric(
        df["energy-kcal_100g"],
        errors="coerce"
    )

    kj = pd.to_numeric(
        df["energy-kj_100g"],
        errors="coerce"
    )

    valid_kcal = (
        kcal.notna()
        & np.isfinite(kcal)
        & (kcal >= 0)
        & (kcal <= MAX_ENERGY_KCAL)
    )

    valid_kj = (
        kj.notna()
        & np.isfinite(kj)
        & (kj >= 0)
        & (kj <= MAX_ENERGY_KJ)
    )

    kcal_from_kj = kj / 4.184

    both_valid = valid_kcal & valid_kj

    difference = (kcal - kcal_from_kj).abs()

    tolerance = np.maximum(
        20.0,
        0.10 * kcal_from_kj
    )

    disagreement = both_valid & (difference > tolerance)

    agreement = both_valid & ~disagreement

    # Start with missing values.
    canonical = pd.Series(
        np.nan,
        index=df.index,
        dtype=float
    )

    source = pd.Series(
        "missing",
        index=df.index,
        dtype="object"
    )

    # Both valid and consistent: use converted kJ.
    canonical.loc[agreement] = (
        kcal_from_kj.loc[agreement]
    )

    source.loc[agreement] = "kJ_agreement"

    # Only kJ valid.
    only_kj = valid_kj & ~valid_kcal

    canonical.loc[only_kj] = (
        kcal_from_kj.loc[only_kj]
    )

    source.loc[only_kj] = "kJ_only"

    # Only kcal valid.
    only_kcal = valid_kcal & ~valid_kj

    canonical.loc[only_kcal] = (
        kcal.loc[only_kcal]
    )

    source.loc[only_kcal] = "kcal_only"

    # Conflicting measurements remain missing.
    source.loc[disagreement] = "disagreement"

    df["energy_kcal_100g"] = canonical
    df["energy_source"] = source
    df["energy_disagreement"] = disagreement.astype("int8")

    # Export full audit.
    energy_audit = pd.DataFrame({
        "code": df["code"],
        "product_name": df["product_name"],
        "original_kcal": kcal,
        "original_kj": kj,
        "converted_kcal_from_kj": kcal_from_kj,
        "canonical_energy_kcal": canonical,
        "energy_source": source,
        "energy_disagreement": disagreement,
    })

    energy_audit.to_csv(
        REPORT_DIR / "energy_harmonization_audit.csv",
        index=False,
        encoding="utf-8"
    )

    print("\n========== ENERGY HARMONIZATION ==========")

    print(source.value_counts())

    print("Final missing energy:", canonical.isna().sum())

    # Remove the original representations.
    df = df.drop(
        columns=[
            "energy-kcal_100g",
            "energy-kj_100g",
        ],
        errors="ignore"
    )

    return df



# ==================================================
# 6. Missingness indicators
# ==================================================

# ==================================================
# 7. Final quality report
# ==================================================

def generate_quality_report(df):

    columns = [
        col for col in (
            ["energy_kcal_100g"] + NUTRITION_COLUMNS
        )
        if col in df.columns
    ]

    report = pd.DataFrame({
        "missing_count": df[columns].isna().sum(),
        "missing_percentage": (
            df[columns].isna().mean() * 100
        ),
        "mean": df[columns].mean(),
        "median": df[columns].median(),
        "minimum": df[columns].min(),
        "maximum": df[columns].max(),
    })

    report.to_csv(
        REPORT_DIR / "cleaned_nutrition_statistics.csv"
    )

    print("\n========== FINAL NUTRITION STATISTICS ==========")
    print(report.to_string())

    print("\nFinal dataset shape:", df.shape)

    print("\nTarget distribution:")

    print(
        df["food_category"]
        .value_counts()
        .to_string()
    )


# ==================================================
# Main pipeline
# ==================================================

def main():

    df = load_data()

    # Remove duplicates.
    df = remove_duplicates(df)

    # Convert measurements.
    df = convert_numerical_columns(df)

    # Validate nutrient quantities.
    df, audit = validate_measurements(df)
    audit.to_csv(REPORT_DIR / "nutrition_validation_audit.csv", index=False)

    # Harmonize energy units.
    df = harmonize_energy(df)

    # Preserve missingness information.
    df = add_indicators(df)

    # Export the cleaned dataset.
    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    # Generate statistics.
    generate_quality_report(df)

    print("\n========== CLEANING COMPLETED ==========")
    print("Cleaned dataset:", OUTPUT_FILE)
    print("Reports:", REPORT_DIR)


if __name__ == "__main__":
    main()
