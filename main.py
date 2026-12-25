
import argparse
import subprocess
import sys
from pathlib import Path

from config import PROJECT_ROOT, DATA_PATH


def run_step(description, module):

    print("\n" + "=" * 65)
    print(description)
    print("=" * 65)

    command = [
        sys.executable,
        "-m",
        module
    ]

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True
    )


def main():

    parser = argparse.ArgumentParser(
        description="Food Product Classification Training Pipeline"
    )

    parser.add_argument(
        "--download",
        action="store_true",
        help="Download a fresh Open Food Facts sample before training."
    )

    args = parser.parse_args()

    print("=" * 65)
    print("FOOD PRODUCT CLASSIFICATION PROJECT")
    print("Complete Training Pipeline")
    print("=" * 65)

    # Step 1: Download data only when explicitly requested
    if args.download:

        run_step(
            "STEP 1: Downloading dataset sample",
            "src.download_sample"
        )

    else:

        raw_data = (
            PROJECT_ROOT
            / "data"
            / "raw"
            / "openfoodfacts_sample.csv"
        )

        if not raw_data.exists():

            raise FileNotFoundError(
                f"Raw dataset not found: {raw_data}\n"
                "Run: py main.py --download"
            )

    # Step 2: Build classification target
    run_step(
        "STEP 2: Building food category labels",
        "src.build_target"
    )

    # Step 3: Clean nutritional data
    run_step(
        "STEP 3: Cleaning nutritional data",
        "src.clean_data"
    )

    # Verify cleaned dataset
    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Cleaned dataset was not generated: {DATA_PATH}"
        )

    # Step 4: Compare models using cross-validation
    run_step(
        "STEP 4: Comparing machine learning models",
        "src.train"
    )

    # Step 5: Final test evaluation and model saving
    run_step(
        "STEP 5: Final evaluation and model saving",
        "src.final_evaluation"
    )

    print("\n" + "=" * 65)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nFinal model:")
    print(PROJECT_ROOT / "models" / "food_classifier.joblib")

    print("\nEvaluation reports:")
    print(PROJECT_ROOT / "reports")


if __name__ == "__main__":
    main()
