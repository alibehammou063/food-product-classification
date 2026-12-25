
import joblib
import pandas as pd

from config import (
    MODEL_DIR,
    NUMERIC_COLUMNS,
    MISSING_COLUMNS
)

from src.features import combine_text_features
from src.validation import validate_measurements, add_indicators
from src.prepare_data import FEATURE_COLUMNS


MODEL_PATH = MODEL_DIR / "food_classifier.joblib"


def get_numeric_input(column):

    value = input(f"{column} (press Enter if unknown): ").strip()

    if value == "":
        return float("nan")

    try:
        number = float(value)

        if number < 0:
            print("Warning: negative value entered. Treating as missing.")
            return float("nan")

        return number

    except ValueError:
        print("Invalid number. Treating as missing.")
        return float("nan")


def create_product():

    print("\nEnter the product information")
    print("--------------------------------")

    product_name = input("Product name: ").strip()

    ingredients_text = input("Ingredients: ").strip()

    product = {
        "product_name": product_name,
        "ingredients_text": ingredients_text
    }

    print("\nEnter nutritional values per 100g.")
    print("Leave a field empty if the information is unavailable.\n")

    for column in NUMERIC_COLUMNS:

        product[column] = get_numeric_input(column)

    # Country is not requested in the final CLI; keep the trained input schema.
    product['countries_tags'] = ''
    data, audit = validate_measurements(pd.DataFrame([product]))
    for _, row in audit[audit.flagged > 0].iterrows():
        print('Warning: invalid measurement treated as missing:', row['check'])
    data = add_indicators(data)
    data['combined_text'] = combine_text_features(data)
    return data[FEATURE_COLUMNS]


def main():

    if not MODEL_PATH.exists():

        print("ERROR: Trained model not found.")
        print("Expected location:", MODEL_PATH)
        print("Run the final evaluation script first.")

        return

    print("Loading trained food classification model...")

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully.")

    while True:

        X = create_product()

        prediction = model.predict(X)[0]

        probabilities = model.predict_proba(X)[0]

        classes = model.classes_

        ranked_predictions = sorted(
            zip(classes, probabilities),
            key=lambda item: item[1],
            reverse=True
        )

        print("\n" + "=" * 45)
        print("FOOD CLASSIFICATION RESULT")
        print("=" * 45)

        print("Predicted category:", prediction)

        print("\nTop 3 predictions:")

        for category, probability in ranked_predictions[:3]:

            print(f"{category}: {probability:.2%}")

        print("\nNote: probabilities are model estimates,")
        print("not guaranteed measures of prediction reliability.")

        print("=" * 45)

        again = input("\nClassify another product? (y/n): ").strip().lower()

        if again != "y":
            break

    print("\nTesting completed.")


if __name__ == "__main__":
    main()
