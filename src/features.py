
import re
import unicodedata

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from config import NUMERIC_COLUMNS, MISSING_COLUMNS


def normalize_text(value):
    """
    Normalize multilingual text without removing
    accents or non-Latin characters.
    """
    if pd.isna(value):
        return ""

    value = str(value)
    value = unicodedata.normalize("NFKC", value)
    value = value.lower()
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def combine_text_features(data):
    """
    Combine product name and ingredient description.
    """
    names = data["product_name"].map(normalize_text)
    ingredients = data["ingredients_text"].map(normalize_text)

    return (names + " " + ingredients).str.strip()


def build_preprocessor():
    """
    Build a preprocessing pipeline for numerical
    and multilingual text features.
    """

    numeric_features = NUMERIC_COLUMNS + MISSING_COLUMNS

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_features
            ),
            (
                "text",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    max_features=30000,
                    min_df=2,
                    sublinear_tf=True
                ),
                "combined_text"
            )
        ],
        remainder="drop"
    )

    return preprocessor



