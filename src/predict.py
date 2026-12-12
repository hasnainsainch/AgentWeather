import os
import glob
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

INFERENCE_PATH = "data/karachi_inference_24h.csv"
FEATURES_PATH = "data/karachi_features.csv"
MODELS_DIR = "models"
OUTPUT_PREDICTIONS_PATH = "data/predictions_24h.csv"


def _load_input_rows() -> pd.DataFrame:
    if os.path.exists(INFERENCE_PATH):
        df = pd.read_csv(INFERENCE_PATH)
        source_name = INFERENCE_PATH
    elif os.path.exists(FEATURES_PATH):
        df = pd.read_csv(FEATURES_PATH).tail(24)
        source_name = FEATURES_PATH
    else:
        raise FileNotFoundError("Na 'data/karachi_inference_24h.csv' mili aur na 'data/karachi_features.csv'.")

    if "time" in df.columns:
        df = df.sort_values("time").reset_index(drop=True)
    print(f"Inference input '{source_name}' se load hua ({len(df)} rows).")
    return df


def _top_factors(model, X_sample: pd.DataFrame, y_sample: np.ndarray | None, feature_cols: list[str], top_n: int = 3) -> list[tuple[str, float]]:
    if hasattr(model, "feature_importances_") and len(getattr(model, "feature_importances_")) == len(feature_cols):
        imp = np.asarray(model.feature_importances_, dtype=float)
        total = float(np.sum(np.abs(imp)))
        if total > 0:
            norm = (np.abs(imp) / total) * 100.0
            order = np.argsort(norm)[::-1][:top_n]
            return [(feature_cols[i], float(norm[i])) for i in order]

    if y_sample is not None and len(X_sample) >= 5:
        try:
            res = permutation_importance(model, X_sample, y_sample, n_repeats=3, random_state=42, n_jobs=1)
            imp = np.maximum(np.asarray(res.importances_mean, dtype=float), 0.0)
            total = float(np.sum(imp))
            if total > 0:
                norm = (imp / total) * 100.0
                order = np.argsort(norm)[::-1][:top_n]
                return [(feature_cols[i], float(norm[i])) for i in order]
        except Exception:
            pass

    return [(col, 0.0) for col in feature_cols[:top_n]]


def predict_next_24h() -> None:
    model_files = sorted(glob.glob(os.path.join(MODELS_DIR, "target_*_24h.joblib")))
    if not model_files:
        raise FileNotFoundError(f"'{MODELS_DIR}' mein koi 'target_*_24h.joblib' model nahi mila. Pehle src/train.py run karein.")

    df = _load_input_rows()
    latest_row = df.iloc[[-1]]

    if "us_aqi" in latest_row.columns:
        print(f"\nLatest Karachi AQI: {float(latest_row['us_aqi'].iloc[0]):.1f}")
    if "temperature_2m" in latest_row.columns:
        print(f"Latest Karachi Temp: {float(latest_row['temperature_2m'].iloc[0]):.1f} C")

    out_df = pd.DataFrame()
    if "time" in df.columns:
        out_df["time"] = df["time"]
    if "timestamp" in df.columns:
        out_df["timestamp"] = df["timestamp"]

    print("\n24-Hour Forecasts (Latest Row):")
    for m_path in model_files:
        bundle = joblib.load(m_path)
        model = bundle["model"]
        feature_cols = bundle["feature_cols"]
        target = bundle["target"]
        pred_col = f"pred_{target}"

        X_all = df.reindex(columns=feature_cols).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        preds_all = model.predict(X_all)
        out_df[pred_col] = preds_all

        latest_pred = float(preds_all[-1])
        print(f" - {pred_col}: {latest_pred:.2f}")

        if target == "target_aqi_24h":
            y_ref = df[target].to_numpy(dtype=float) if target in df.columns else None
            if y_ref is not None:
                valid_mask = ~np.isnan(y_ref)
                X_eval = X_all.loc[valid_mask]
                y_eval = y_ref[valid_mask]
            else:
                X_eval, y_eval = X_all, None

            top_3 = _top_factors(model, X_eval, y_eval, feature_cols, top_n=3)
            print("\nTop 3 Factors driving target_aqi_24h:")
            for feat, score in top_3:
                print(f" - {feat}: {score:.1f}%")

    os.makedirs("data", exist_ok=True)
    out_df.to_csv(OUTPUT_PREDICTIONS_PATH, index=False)
    print(f"\nDone! 24h predictions '{OUTPUT_PREDICTIONS_PATH}' mein save ho gayin.")


if __name__ == "__main__":
    predict_next_24h()