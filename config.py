
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "food_products_cleaned.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models"

# Target
TARGET_COLUMN = "food_category"

# Text features
TEXT_COLUMNS = [
    "product_name",
    "ingredients_text"
]

# Numerical nutritional features
NUMERIC_COLUMNS = [
    "energy_kcal_100g",
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "salt_100g",
    "sodium_100g"
]

# Missingness indicators
MISSING_COLUMNS = [
    "energy_kcal_100g_missing",
    "fat_100g_missing",
    "saturated-fat_100g_missing",
    "carbohydrates_100g_missing",
    "sugars_100g_missing",
    "fiber_100g_missing",
    "proteins_100g_missing",
    "salt_100g_missing",
    "sodium_100g_missing"
]

RANDOM_STATE = 42
TEST_SIZE = 0.20

CATEGORY_COLUMNS = ["countries_tags"]
