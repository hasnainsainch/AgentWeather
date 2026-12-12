import os
import pandas as pd


RAW_PATH = "data/karachi_raw.csv"
FEATURES_PATH = "data/karachi_features.csv"
INFERENCE_PATH = "data/karachi_inference_24h.csv"

CORE_METRICS = [
    "us_aqi",
    "temperature_2m",
    "precipitation",
    "precipitation_probability",
    "uv_index",
    "wind_speed_10m",
    "wind_direction_10m",
    "relative_humidity_2m",
]


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Time-based interpolation followed by ffill/bfill and median fallback."""
    df = df.sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)
    df = df.set_index("time")

    numeric_cols = df.select_dtypes(include="number").columns
    df[numeric_cols] = df[numeric_cols].interpolate(method="time", limit_direction="both")
    df[numeric_cols] = df[numeric_cols].ffill().bfill()

    for col in numeric_cols:
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(0.0 if pd.isna(median_val) else median_val)

    return df.reset_index()


def create_features() -> None:
    print("Raw data load ho raha hai...")
    df = pd.read_csv(RAW_PATH)
    df["time"] = pd.to_datetime(df["time"])

    # Step 1: Imputation
    df = impute_missing_values(df)

    # Step 2: Time-based features
    df["hour"] = df["time"].dt.hour
    df["day"] = df["time"].dt.day
    df["month"] = df["time"].dt.month
    df["day_of_week"] = df["time"].dt.dayofweek

    # Step 3: Lag, rate-of-change, and rolling features across core metrics
    for col in CORE_METRICS:
        if col not in df.columns:
            continue
        df[f"{col}_lag_1"] = df[col].shift(1)
        df[f"{col}_lag_3"] = df[col].shift(3)
        df[f"{col}_lag_24"] = df[col].shift(24)
        df[f"{col}_diff_1h"] = df[col] - df[f"{col}_lag_1"]
        df[f"{col}_roll_mean_6h"] = df[col].rolling(window=6, min_periods=1).mean()
        df[f"{col}_roll_mean_24h"] = df[col].rolling(window=24, min_periods=1).mean()

    # Step 4: 24-hour-ahead targets for all 6 metrics
    target_map = {
        "target_aqi_24h": "us_aqi",
        "target_temp_24h": "temperature_2m",
        "target_precip_24h": "precipitation",
        "target_rain_prob_24h": "precipitation_probability",
        "target_humidity_24h": "relative_humidity_2m",
        "target_uv_24h": "uv_index",
        "target_wind_speed_24h": "wind_speed_10m",
        "target_wind_dir_24h": "wind_direction_10m",
    }
    for target_col, src_col in target_map.items():
        if src_col in df.columns:
            df[target_col] = df[src_col].shift(-24)

    # Feature columns (exclude raw target columns from input features)
    feature_df = df.dropna(subset=list(target_map.keys())).copy()
    # Drop initial rows where 24h lag/rolling features were NaN
    feature_cols_to_check = [c for c in feature_df.columns if c.endswith("_lag_24")]
    feature_df = feature_df.dropna(subset=feature_cols_to_check).reset_index(drop=True)

    # Newest 24 rows (without future targets) for inference/forecasting only
    inference_df = df.tail(24).copy().reset_index(drop=True)

    os.makedirs("data", exist_ok=True)
    feature_df.to_csv(FEATURES_PATH, index=False)
    inference_df.to_csv(INFERENCE_PATH, index=False)

    print(f"Done! Training/feature rows: {len(feature_df)} -> '{FEATURES_PATH}'")
    print(f"Newest 24h inference rows: {len(inference_df)} -> '{INFERENCE_PATH}'")
    print(f"Total columns: {len(feature_df.columns)}")


if __name__ == "__main__":
    create_features()