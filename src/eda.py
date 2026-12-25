
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "raw" / "openfoodfacts_sample.csv"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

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


# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

def load_data():
    """Load the sampled Open Food Facts dataset."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Run the acquisition script first."
        )

    df = pd.read_csv(
        DATA_FILE,
        encoding="utf-8",
        low_memory=False
    )

    print("\n========== DATASET OVERVIEW ==========")
    print("Shape:", df.shape)
    print("\nFirst five records:")
    print(df.head())

    return df


# --------------------------------------------------
# 2. General dataset inspection
# --------------------------------------------------

def inspect_structure(df):

    print("\n========== DATA TYPES ==========")
    print(df.dtypes)

    print("\n========== DATASET INFORMATION ==========")
    df.info()

    print("\n========== DESCRIPTIVE STATISTICS ==========")
    print(df.describe(include="all").T)

    print("\n========== MISSING VALUES ==========")

    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": (
            df.isna().mean() * 100
        )
    }).sort_values(
        "missing_percentage",
        ascending=False
    )

    print(missing.to_string())

    missing.to_csv(
        REPORT_DIR / "missing_values.csv"
    )

    return missing


# --------------------------------------------------
# 3. Duplicate analysis
# --------------------------------------------------

def analyze_duplicates(df):

    print("\n========== DUPLICATE ANALYSIS ==========")

    print(
        "Exact duplicate rows:",
        df.duplicated().sum()
    )

    if "code" in df.columns:

        codes = df["code"].dropna().astype(str)

        print(
            "Duplicate product codes:",
            codes.duplicated().sum()
        )

        print(
            "Unique product codes:",
            codes.nunique()
        )


# --------------------------------------------------
# 4. Category analysis
# --------------------------------------------------

def analyze_categories(df):

    print("\n========== CATEGORY ANALYSIS ==========")

    for column in [
        "categories",
        "categories_tags",
        "categories_hierarchy"
    ]:

        if column not in df.columns:
            continue

        print(f"\nTop categories in {column}:")

        print(
            df[column]
            .dropna()
            .astype(str)
            .value_counts()
            .head(20)
        )

        # Preserve the original category strings.
        # Do not define the final target at this stage.


# --------------------------------------------------
# 5. Nutritional data analysis
# --------------------------------------------------

def analyze_nutrition(df):

    print("\n========== NUTRITIONAL ANALYSIS ==========")

    available = [
        col for col in NUTRITION_COLUMNS
        if col in df.columns
    ]

    if not available:
        print("No expected nutritional columns found.")
        return

    nutrition = df[available].apply(
        pd.to_numeric,
        errors="coerce"
    )

    print("\nNutritional descriptive statistics:")
    print(nutrition.describe().T)

    print("\nNegative values:")

    print(
        (nutrition < 0).sum()
    )

    print("\nValues above 100:")

    print(
        (nutrition > 100).sum()
    )

    # These are screening indicators, not automatic
    # decisions to delete observations.

    nutrition.describe().T.to_csv(
        REPORT_DIR / "nutrition_statistics.csv"
    )

    return nutrition


# --------------------------------------------------
# 6. Visualizations
# --------------------------------------------------


def generate_visualizations(df, missing, nutrition):

    sns.set_theme(style="whitegrid")

    # ==========================================
    # 1. Missing-value visualization
    # ==========================================

    missing_top = (
        missing[missing["missing_percentage"] > 0]
        .head(20)
    )

    if not missing_top.empty:

        plot_data = (
            missing_top[["missing_percentage"]]
            .rename_axis("column")
            .reset_index()
        )

        plt.figure(figsize=(11, 7))

        sns.barplot(
            data=plot_data,
            x="missing_percentage",
            y="column"
        )

        plt.title("Top 20 columns by missing-value percentage")
        plt.xlabel("Missing values (%)")
        plt.ylabel("Column")

        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / "missing_values.png",
            dpi=300
        )

        plt.close()

    # ==========================================
    # 2. Category distribution
    # ==========================================

    if "categories_tags" in df.columns:

        top_categories = (
            df["categories_tags"]
            .dropna()
            .astype(str)
            .value_counts()
            .head(15)
        )

        if not top_categories.empty:

            plt.figure(figsize=(12, 7))

            top_categories.sort_values().plot(
                kind="barh"
            )

            plt.title("Most frequent original category labels")
            plt.xlabel("Number of products")
            plt.ylabel("Category")

            plt.tight_layout()

            plt.savefig(
                FIGURE_DIR / "category_distribution.png",
                dpi=300
            )

            plt.close()

    # ==========================================
    # 3. Nutritional distributions
    # ==========================================

    if nutrition is not None:

        for column in nutrition.columns:

            values = nutrition[column].dropna()

            values = values[
                np.isfinite(values) & (values >= 0)
            ]

            if values.empty:
                continue

            # Restrict visualization to the 99th percentile.
            # This does NOT modify the original dataset.

            upper_limit = values.quantile(0.99)

            plot_values = values[
                values <= upper_limit
            ]

            plt.figure(figsize=(9, 5))

            sns.histplot(
                plot_values,
                bins=40,
                kde=True
            )

            plt.title(
                f"Distribution of {column} "
                "(99th percentile visualization)"
            )

            plt.xlabel(column)
            plt.ylabel("Frequency")

            plt.tight_layout()

            plt.savefig(
                FIGURE_DIR / f"{column}_distribution.png",
                dpi=300
            )

            plt.close()

    print("\nAll visualizations generated successfully.")



# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():

    df = load_data()

    missing = inspect_structure(df)

    analyze_duplicates(df)

    analyze_categories(df)

    nutrition = analyze_nutrition(df)

    generate_visualizations(
        df,
        missing,
        nutrition
    )

    print("\n========== EDA COMPLETED ==========")

    print("Reports saved in:", REPORT_DIR)
    print("Figures saved in:", FIGURE_DIR)


if __name__ == "__main__":
    main()
