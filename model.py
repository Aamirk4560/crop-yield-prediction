"""Crop yield model trained on data/agricultural_yield.csv.

Run `python model.py` to print its cross-validated scores.
"""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate

DATA_FILE = Path(__file__).parent / "data" / "agricultural_yield.csv"
TARGET = "Yield_kg_per_hectare"
FEATURES = {
    "Soil_Quality": "Soil quality (0-100)",
    "Seed_Variety": "Seed variety (1 = improved)",
    "Fertilizer_Amount_kg_per_hectare": "Fertilizer (kg/ha)",
    "Sunny_Days": "Sunny days",
    "Rainfall_mm": "Rainfall (mm)",
    "Irrigation_Schedule": "Irrigation (times per season)",
}


def prepare(data: pd.DataFrame) -> pd.DataFrame:
    """Check an uploaded table and fill gaps in the model's inputs with the median."""
    missing = [column for column in FEATURES if column not in data.columns]
    if missing:
        raise ValueError(f"The CSV is missing these columns: {', '.join(missing)}")
    data = data.reset_index(drop=True)
    columns = list(FEATURES)
    data[columns] = data[columns].apply(pd.to_numeric, errors="coerce")
    data[columns] = data[columns].fillna(data[columns].median())
    if data.empty or data[columns].isna().any().any():
        raise ValueError("At least one required column has no numbers in it.")
    return data


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_FILE)


def train_model() -> LinearRegression:
    data = load_data()
    return LinearRegression().fit(data[list(FEATURES)], data[TARGET])


def predict(model: LinearRegression, data: pd.DataFrame) -> pd.Series:
    prediction = model.predict(data[list(FEATURES)]).clip(min=0)
    return pd.Series(prediction, index=data.index, name="Predicted yield (kg/ha)")


def evaluate() -> dict[str, float]:
    data = load_data()
    folds = KFold(5, shuffle=True, random_state=42)
    result = cross_validate(
        LinearRegression(),
        data[list(FEATURES)],
        data[TARGET],
        cv=folds,
        scoring={"r2": "r2", "mean_absolute_error": "neg_mean_absolute_error"},
    )
    return {
        "r2": float(result["test_r2"].mean()),
        "mean_absolute_error": float(-result["test_mean_absolute_error"].mean()),
    }


if __name__ == "__main__":
    for name, value in evaluate().items():
        print(f"{name}: {value:.3f}")
