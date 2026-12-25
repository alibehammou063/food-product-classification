
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "raw" / "openfoodfacts_sample.csv"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)


NUTRITION_COLUMNS = [
    "energy-kcal_100g",
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "salt_100g",
]


def main():

    df = pd.read_csv(
        DATA_FILE,
        encoding="utf-8",
        low_memory=False
    )

    available = [
        col for col in NUTRITION_COLUMNS
        if col in df.columns
    ]

    for col in available:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    print("\n========== EXTREME VALUE INVESTIGATION ==========")

    for col in available:

        series = df[col]

        print(f"\nVARIABLE: {col}")

        print("Missing:", series.isna().sum())
        print("Negative:", (series < 0).sum())

        # Energy is not measured in grams.
        # For other nutrient columns, values above 100
        # are physically invalid per 100g.

        if col != "energy-kcal_100g":
            print("Above 100:", (series > 100).sum())

        print("\nLargest 10 observations:")

        suspicious = df.loc[
            series.nlargest(10).index,
            [
                "code",
                "product_name",
                col
            ]
        ]

        print(suspicious.to_string(index=False))

    # ==========================================
    # Export physically impossible measurements
    # ==========================================

    invalid_parts = []

    for col in available:

        if col == "energy-kcal_100g":

            # Negative energy is invalid.
            mask = df[col] < 0

        else:

            # Nutrient quantities per 100g cannot
            # physically exceed 100g.
            mask = (df[col] < 0) | (df[col] > 100)

        part = df.loc[
            mask,
            ["code", "product_name", col]
        ].copy()

        part["variable"] = col
        part = part.rename(
            columns={col: "observed_value"}
        )

        invalid_parts.append(part)

    if invalid_parts:

        invalid_df = pd.concat(
            invalid_parts,
            ignore_index=True
        )

        invalid_df.to_csv(
            REPORT_DIR / "invalid_nutritional_values.csv",
            index=False
        )

    # ==========================================
    # Export extreme energy observations
    # ==========================================

    if "energy-kcal_100g" in df.columns:

        extreme_energy = df.loc[
            df["energy-kcal_100g"] > 1000,
            [
                "code",
                "product_name",
                "energy-kcal_100g",
                "energy-kj_100g"
            ]
        ]

        extreme_energy.to_csv(
            REPORT_DIR / "extreme_energy_values.csv",
            index=False
        )

    print("\nInvestigation completed.")
    print("Results saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()
