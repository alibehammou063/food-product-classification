
import json
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from config import (
    REPORTS_DIR,
    MODEL_DIR,
    NUMERIC_COLUMNS,
    MISSING_COLUMNS,
    RANDOM_STATE
)

from src.prepare_data import load_dataset, split_dataset, FEATURE_COLUMNS
from src.models import model_registry


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load data and reproduce the original stratified split
    data = load_dataset()

    X_train, X_test, y_train, y_test = split_dataset(data)

    # Build and train the selected model
    comparison = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    if set(comparison["Model"]) != set(model_registry()):
        raise RuntimeError("Incomplete comparison: run src.train first")
    selected = comparison.sort_values("Macro F1", ascending=False).iloc[0]["Model"]
    model = model_registry()[selected]

    print("Training the selected model...")

    model.fit(X_train, y_train)

    # Evaluate once on the untouched test set
    print("Evaluating on the test set...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions, average="macro"
    )
    weighted_f1 = f1_score(
        y_test, predictions, average="weighted"
    )

    print("\nFINAL TEST RESULTS")
    print("------------------")
    print(f"Accuracy:   {accuracy:.4f}")
    print(f"Macro F1:   {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    # Detailed classification report
    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        REPORTS_DIR / "final_test_classification_report.csv"
    )

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Confusion matrix
    labels = sorted(y_test.unique())

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    matrix_df.to_csv(
        REPORTS_DIR / "final_test_confusion_matrix.csv"
    )

    # Save test metrics
    metrics = {
        "selected_model": selected,
        "protocol": "group-disjoint holdout; three-fold group CV",
        "shared_nonempty_text_groups": 0,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "test_products": int(len(y_test)),
        "training_products": int(len(y_train))
    }

    # Optional metadata availability sensitivity, not used for model selection.
    if "Country" in selected:
        masked = X_test.copy()
        masked["countries_tags"] = ""
        p_masked = model.predict(masked)
        metrics["macro_f1_without_country"] = float(f1_score(y_test, p_masked, average="macro"))
        metrics["accuracy_without_country"] = float(accuracy_score(y_test, p_masked))

    with open(
        REPORTS_DIR / "final_test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    # Refit the selected model on all labeled data
    # for the final reusable deployment model.
    print("\nRefitting model on all labeled products...")

    X_all = data[
        FEATURE_COLUMNS
    ]

    y_all = data["food_category"]

    final_model = model_registry()[selected]
    final_model.fit(X_all, y_all)

    model_path = MODEL_DIR / "food_classifier.joblib"

    joblib.dump(final_model, model_path)

    print("\nFinal model saved to:", model_path)
    print("Evaluation reports saved to:", REPORTS_DIR)


if __name__ == "__main__":
    main()
