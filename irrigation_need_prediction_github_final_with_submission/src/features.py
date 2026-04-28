"""Feature engineering utilities for the irrigation need prediction project."""

from __future__ import annotations

import pandas as pd


def build_clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the final clean feature set used by the best CatBoost model.

    Parameters
    ----------
    df:
        Input dataframe containing the raw competition features except the target.

    Returns
    -------
    pd.DataFrame
        Copy of the input dataframe with engineered features added.
    """
    df = df.copy()

    df["moisture_temp_interaction"] = df["Soil_Moisture"] * df["Temperature_C"]
    df["sun_temp_interaction"] = df["Sunlight_Hours"] * df["Temperature_C"]
    df["dryness_index"] = (
        df["Temperature_C"] * df["Sunlight_Hours"] * (df["Wind_Speed_kmh"] + 1)
    ) / (df["Humidity"] + 1)
    df["rainfall_per_area"] = df["Rainfall_mm"] / (df["Field_Area_hectare"] + 1e-6)
    df["previous_irrigation_per_area"] = (
        df["Previous_Irrigation_mm"] / (df["Field_Area_hectare"] + 1e-6)
    )
    df["water_balance_proxy"] = (
        df["Rainfall_mm"] + df["Previous_Irrigation_mm"] - df["dryness_index"]
    )

    return df


def get_categorical_feature_indices(df: pd.DataFrame) -> list[int]:
    """Return categorical feature indices for CatBoost."""
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    return [df.columns.get_loc(col) for col in cat_cols]
