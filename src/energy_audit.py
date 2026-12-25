
from pathlib import Path

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "raw" / "openfoodfacts_sample.csv"
OUTPUT_FILE = ROOT / "reports" / "energy_unit_audit.csv"


def main():

    df = pd.read_csv(
        DATA_FILE,
        encoding="utf-8",
        low_memory=False
    )

    for column in ["energy-kcal_100g", "energy-kj_100g"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    kcal = df["energy-kcal_100g"]
    kj = df["energy-kj_100g"]

    audit = df[
        [
            "code",
            "product_name",
            "energy-kcal_100g",
            "energy-kj_100g"
        ]
    ].copy()

    audit["expected_kcal_from_kj"] = kj / 4.184

    audit["ratio_kcal_to_kj"] = (
        kcal / kj.replace(0, np.nan)
    )

    audit["possible_unit_inconsistency"] = (
        kcal.notna()
        & kj.notna()
        & (
            (kcal > 1000)
            | (audit["expected_kcal_from_kj"] < 0)
        )
    )

    audit.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("Energy audit completed.")
    print("Saved to:", OUTPUT_FILE)

    print("\nRecords with both energy measurements:")
    print(
        audit[
            ["energy-kcal_100g", "energy-kj_100g"]
        ].notna().all(axis=1).sum()
    )

    print("\nPossible inconsistencies:")
    print(
        audit["possible_unit_inconsistency"].sum()
    )


if __name__ == "__main__":
    main()
