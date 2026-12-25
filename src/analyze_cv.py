
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from config import REPORTS_DIR, RANDOM_STATE
from src.prepare_data import load_dataset, split_dataset, training_groups
from src.models import model_registry


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    data = load_dataset()

    X_train, X_test, y_train, y_test = split_dataset(data)

    # Do not use the test set for this analysis.
    del X_test, y_test

    model = model_registry()[pd.read_csv(REPORTS_DIR / "model_comparison.csv").iloc[0]["Model"]]

    cv = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    print("Generating out-of-fold predictions...")

    predictions = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=list(cv.split(X_train, y_train, training_groups(data, X_train))),
        n_jobs=1
    )

    # Classification report
    report = classification_report(
        y_train,
        predictions,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        REPORTS_DIR / "combined_classification_report.csv"
    )

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_train,
            predictions,
            zero_division=0
        )
    )

    # Confusion matrix
    labels = sorted(y_train.unique())

    matrix = confusion_matrix(
        y_train,
        predictions,
        labels=labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    matrix_df.to_csv(
        REPORTS_DIR / "combined_confusion_matrix.csv"
    )

    print("\nCONFUSION MATRIX")
    print(matrix_df)

    print("\nReports saved in:", REPORTS_DIR)


if __name__ == "__main__":
    main()
