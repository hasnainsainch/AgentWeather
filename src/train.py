import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

FEATURES_PATH = "data/karachi_features.csv"
MODELS_DIR = "models"
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")


def _build_regressor():
    try:
        return HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_depth=8,
            random_state=42,
        )
    except Exception:
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            random_state=42,
            n_jobs=-1,
        )


def train_models() -> None:
    if not os.path.exists(FEATURES_PATH):
        raise FileNotFoundError(f"'{FEATURES_PATH}' nahi mili. Pehle src/features.py run karein.")

    print("Features dataset load ho raha hai...")
    df = pd.read_csv(FEATURES_PATH)
    if "time" in df.columns:
        df = df.sort_values("time").reset_index(drop=True)

    target_cols = [c for c in df.columns if c.startswith("target_") and c.endswith("_24h")]
    if not target_cols:
        raise ValueError("Koi 'target_*_24h' column nahi mila. src/features.py check karein.")

    drop_cols = set(target_cols + ["time", "timestamp"])
    feature_cols = [
        c for c in df.columns
        if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not feature_cols:
        raise ValueError("Koi numeric feature column nahi mila.")

    os.makedirs(MODELS_DIR, exist_ok=True)
    metrics_summary = {}

    for target in target_cols:
        sub = df[feature_cols + [target]].replace([np.inf, -np.inf], np.nan).dropna(subset=[target]).copy()
        if len(sub) < 50:
            print(f"Skip '{target}': rows kam hain ({len(sub)}).")
            continue

        X = sub[feature_cols].fillna(0.0)
        y = sub[target].astype(float)

        split_idx = max(1, int(len(sub) * 0.8))
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

        model = _build_regressor()
        model.fit(X_train, y_train)

        val_preds = model.predict(X_val) if len(X_val) > 0 else model.predict(X_train)
        val_true = y_val if len(y_val) > 0 else y_train

        mae = float(mean_absolute_error(val_true, val_preds))
        rmse = float(root_mean_squared_error(val_true, val_preds))

        model_path = os.path.join(MODELS_DIR, f"{target}.joblib")
        joblib.dump(
            {
                "model": model,
                "feature_cols": feature_cols,
                "target": target,
            },
            model_path,
        )

        metrics_summary[target] = {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "model_file": model_path,
        }
        print(f"Trained {target} -> MAE: {mae:.4f}, RMSE: {rmse:.4f} | saved: {model_path}")

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    print(f"Done! {len(metrics_summary)} target models train aur save ho gaye. Metrics: {METRICS_PATH}")


if __name__ == "__main__":
    train_models()