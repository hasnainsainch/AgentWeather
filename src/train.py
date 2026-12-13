import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor

FEATURES_PATH = "data/karachi_features.csv"
MODELS_DIR = "models"
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")
COMPARISON_CSV = os.path.join(MODELS_DIR, "model_comparison.csv")


def _get_candidate_models():
    return {
        "Linear_Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0)),
        ]),
        "Classical_HistGB": HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_depth=8,
            random_state=42,
        ),
        "Classical_RandomForest": RandomForestRegressor(
            n_estimators=80,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        ),
        "DeepLearning_MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPRegressor(
                hidden_layer_sizes=(64, 32),
                max_iter=120,
                early_stopping=True,
                random_state=42,
            )),
        ]),
    }


def _eval_metrics(y_true, y_pred):
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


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
    comparison_rows = []

    for target in target_cols:
        sub = df[feature_cols + [target]].replace([np.inf, -np.inf], np.nan).dropna(subset=[target]).copy()
        if len(sub) < 50:
            print(f"Skip '{target}': rows kam hain ({len(sub)}).")
            continue

        X = sub[feature_cols].fillna(0.0)
        y = sub[target].astype(float)

        # 24h Naive Persistence Baseline: value 24h earlier
        naive_full = y.shift(24).bfill()

        split_idx = max(1, int(len(sub) * 0.8))
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
        naive_val = naive_full.iloc[split_idx:] if len(X_val) > 0 else naive_full.iloc[:split_idx]
        val_true = y_val if len(X_val) > 0 else y_train

        baseline_scores = _eval_metrics(val_true, naive_val)
        comparison_rows.append({
            "target": target,
            "model_name": "Naive_Baseline_24h",
            "family": "Baseline",
            **baseline_scores,
            "is_best": False,
        })

        best_name = None
        best_model = None
        best_scores = None
        all_model_scores = {"Naive_Baseline_24h": baseline_scores}

        for name, model in _get_candidate_models().items():
            model.fit(X_train, y_train)
            preds = model.predict(X_val) if len(X_val) > 0 else model.predict(X_train)
            scores = _eval_metrics(val_true, preds)
            all_model_scores[name] = scores

            if best_scores is None or scores["rmse"] < best_scores["rmse"]:
                best_name = name
                best_model = model
                best_scores = scores

        for name, scores in all_model_scores.items():
            if name == "Naive_Baseline_24h":
                continue
            family = name.split("_")[0]
            comparison_rows.append({
                "target": target,
                "model_name": name,
                "family": family,
                **scores,
                "is_best": (name == best_name),
            })

        model_path = os.path.join(MODELS_DIR, f"{target}.joblib")
        joblib.dump(
            {
                "model": best_model,
                "model_name": best_name,
                "feature_cols": feature_cols,
                "target": target,
            },
            model_path,
        )

        beats_baseline = best_scores["rmse"] < baseline_scores["rmse"]
        metrics_summary[target] = {
            "best_model": best_name,
            "mae": best_scores["mae"],
            "rmse": best_scores["rmse"],
            "r2": best_scores["r2"],
            "baseline_rmse": baseline_scores["rmse"],
            "beats_baseline": beats_baseline,
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "model_file": model_path,
            "all_models": all_model_scores,
        }
        print(
            f"{target} -> Best: {best_name} | RMSE: {best_scores['rmse']:.3f} "
            f"(Baseline: {baseline_scores['rmse']:.3f}) | R2: {best_scores['r2']:.3f}"
        )

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    pd.DataFrame(comparison_rows).to_csv(COMPARISON_CSV, index=False)
    print(f"\nDone! {len(metrics_summary)} targets trained. Saved: {METRICS_PATH} & {COMPARISON_CSV}")


if __name__ == "__main__":
    train_models()