
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion

from config import NUMERIC_COLUMNS, MISSING_COLUMNS


def numeric_pipeline():

    numeric_features = NUMERIC_COLUMNS + MISSING_COLUMNS

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])


def text_vectorizer():

    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=30000,
        min_df=2,
        sublinear_tf=True,
        strip_accents=None
    )


def build_logistic_regression(feature_type):

    if feature_type == "nutrition":

        preprocessing = ColumnTransformer([
            (
                "numeric",
                numeric_pipeline(),
                NUMERIC_COLUMNS + MISSING_COLUMNS
            )
        ])

    elif feature_type == "text":

        preprocessing = ColumnTransformer([
            (
                "text",
                text_vectorizer(),
                "combined_text"
            )
        ])

    elif feature_type == "combined":

        preprocessing = ColumnTransformer([
            (
                "numeric",
                numeric_pipeline(),
                NUMERIC_COLUMNS + MISSING_COLUMNS
            ),
            (
                "text",
                text_vectorizer(),
                "combined_text"
            )
        ])

    else:
        raise ValueError("Unknown feature configuration")

    return Pipeline([
        ("preprocessing", preprocessing),
        (
            "classifier",
            LogisticRegression(
                max_iter=500,
                class_weight="balanced",
                random_state=42
            )
        )
    ])


def build_naive_bayes():

    return Pipeline([
        (
            "preprocessing",
            ColumnTransformer([
                (
                    "text",
                    text_vectorizer(),
                    "combined_text"
                )
            ])
        ),
        ("classifier", MultinomialNB(alpha=0.1))
    ])


def build_knn():

    return Pipeline([
        (
            "preprocessing",
            ColumnTransformer([
                (
                    "numeric",
                    numeric_pipeline(),
                    NUMERIC_COLUMNS + MISSING_COLUMNS
                )
            ])
        ),
        (
            "classifier",
            KNeighborsClassifier(
                n_neighbors=5,
                weights="distance",
                metric="euclidean"
            )
        )
    ])

def word_character_vectorizer():

    return FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                max_features=30000,
                min_df=2,
                sublinear_tf=True
            )
        ),
        (
            "character",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                max_features=30000,
                min_df=2,
                sublinear_tf=True
            )
        )
    ])

def build_logistic_regression_word_char():

    preprocessing = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline(),
            NUMERIC_COLUMNS + MISSING_COLUMNS
        ),
        (
            "text",
            word_character_vectorizer(),
            "combined_text"
        )
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        (
            "classifier",
            LogisticRegression(
                max_iter=500,
                class_weight="balanced",
                random_state=42
            )
        )
    ])


def model_registry():
    baseline = Pipeline([('preprocessing', ColumnTransformer([('numeric', numeric_pipeline(), NUMERIC_COLUMNS+MISSING_COLUMNS)])), ('classifier', DummyClassifier(strategy='most_frequent'))])
    character = build_logistic_regression('text')
    character.set_params(preprocessing=ColumnTransformer([('text', TfidfVectorizer(analyzer='char', ngram_range=(3,5), max_features=30000, min_df=2, sublinear_tf=True), 'combined_text')]))
    country = build_logistic_regression_word_char()
    country.set_params(preprocessing=ColumnTransformer([('numeric',numeric_pipeline(),NUMERIC_COLUMNS+MISSING_COLUMNS),('text',word_character_vectorizer(),'combined_text'),('countries',CountVectorizer(token_pattern=r'[^,\s]+',binary=True,min_df=2),'countries_tags')]))
    return {'Majority baseline':baseline,'LR - Nutrition':build_logistic_regression('nutrition'),'LR - Word':build_logistic_regression('text'),'NB - Word':build_naive_bayes(),'KNN - Nutrition':build_knn(),'LR - Word + Nutrition':build_logistic_regression('combined'),'LR - Character':character,'LR - Word + Character + Nutrition':build_logistic_regression_word_char(),'LR - Word + Character + Nutrition + Country':country}
