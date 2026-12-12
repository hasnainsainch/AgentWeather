import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

try:
    import shap
except Exception:
    shap = None

try:
    from src.agent import app as agent_app
except Exception:
    agent_app = None

st.set_page_config(page_title="AgentWeather - Karachi", page_icon="🌤️", layout="wide")

st.title("🌤️ AgentWeather: Karachi 24-Hour Weather & AQI Forecast")
st.caption("24h ML Forecasting + Explainability + LangGraph Agent + Hopsworks Feature Store")


def get_aqi_status(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 150:
        return "Unhealthy (Sensitive)"
    elif aqi <= 200:
        return "Unhealthy"
    return "Very Unhealthy"


@st.cache_data
def load_dataset() -> pd.DataFrame:
    path = "data/karachi_features.csv"
    df = pd.read_csv(path)
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
        df = df.sort_values("time").reset_index(drop=True)
    return df


@st.cache_resource
def load_aqi_bundle():
    bundle_path = "models/target_aqi_24h.joblib"
    if os.path.exists(bundle_path):
        return joblib.load(bundle_path)
    if os.path.exists("models/aqi_model.pkl"):
        legacy_model = joblib.load("models/aqi_model.pkl")
        fallback_cols = [
            "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
            "pm2_5", "pm10", "us_aqi", "hour", "day_of_week",
            "aqi_lag_1", "aqi_lag_3", "aqi_lag_24"
        ]
        return {"model": legacy_model, "feature_cols": fallback_cols, "target": "target_aqi_24h"}
    return None


def compute_top_factors(model, df: pd.DataFrame, feature_cols: list[str], target_col: str = "target_aqi_24h") -> list[tuple[str, float]]:
    valid_cols = [c for c in feature_cols if c in df.columns]
    if not valid_cols:
        return []
    X_sub = df[valid_cols].tail(120).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if hasattr(model, "feature_importances_") and len(getattr(model, "feature_importances_")) == len(valid_cols):
        imp = np.abs(np.asarray(model.feature_importances_, dtype=float))
        if imp.sum() > 0:
            pct = (imp / imp.sum()) * 100.0
            order = np.argsort(pct)[::-1][:5]
            return [(valid_cols[i], float(pct[i])) for i in order]

    if target_col in df.columns and len(X_sub) >= 10:
        y_sub = df[target_col].tail(120).to_numpy(dtype=float)
        mask = ~np.isnan(y_sub)
        if mask.sum() >= 10:
            res = permutation_importance(model, X_sub.loc[mask], y_sub[mask], n_repeats=3, random_state=42, n_jobs=1)
            imp = np.maximum(np.asarray(res.importances_mean, dtype=float), 0.0)
            if imp.sum() > 0:
                pct = (imp / imp.sum()) * 100.0
                order = np.argsort(pct)[::-1][:5]
                return [(valid_cols[i], float(pct[i])) for i in order]

    return [(c, 0.0) for c in valid_cols[:3]]


df = load_dataset()
bundle = load_aqi_bundle()

preds_df = None
if os.path.exists("data/predictions_24h.csv"):
    preds_df = pd.read_csv("data/predictions_24h.csv")

metrics_data = {}
if os.path.exists("models/metrics.json"):
    with open("models/metrics.json", "r", encoding="utf-8") as f:
        metrics_data = json.load(f)

sync_status = {}
if os.path.exists("data/hopsworks_sync_status.json"):
    with open("data/hopsworks_sync_status.json", "r", encoding="utf-8") as f:
        sync_status = json.load(f)

ctrl_col1, ctrl_col2 = st.columns([1, 2])
with ctrl_col1:
    language = st.radio("Advisory Language / زبان", ["English", "Urdu"], horizontal=True)

with ctrl_col2:
    st.write("")
    run_btn = st.button("🔄 Generate Live Forecast & AI Advisory", type="primary")

current_aqi = float(df["us_aqi"].iloc[-1]) if "us_aqi" in df.columns else 0.0

if preds_df is not None and "pred_target_aqi_24h" in preds_df.columns and len(preds_df) > 0:
    predicted_aqi = float(preds_df["pred_target_aqi_24h"].iloc[-1])
elif bundle is not None:
    cols = [c for c in bundle["feature_cols"] if c in df.columns]
    X_last = df[cols].iloc[[-1]].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    predicted_aqi = float(bundle["model"].predict(X_last)[0])
else:
    predicted_aqi = current_aqi

delta = predicted_aqi - current_aqi

col1, col2, col3 = st.columns(3)
col1.metric("Latest Karachi AQI", f"{current_aqi:.1f}")
col2.metric("Predicted AQI (24h Later)", f"{predicted_aqi:.1f}", f"{delta:+.1f}")
col3.metric("Status (24h)", get_aqi_status(predicted_aqi))

if preds_df is not None and len(preds_df) > 0:
    st.subheader("📋 Latest 24h Forecast Values")
    latest_pred_row = preds_df.tail(1).T.reset_index()
    latest_pred_row.columns = ["Forecast Column", "Latest Value"]
    st.dataframe(latest_pred_row, use_container_width=True)

if run_btn:
    top_factors = compute_top_factors(bundle["model"], df, bundle["feature_cols"]) if bundle else []
    factors_text = ", ".join([f"{k} ({v:.1f}%)" for k, v in top_factors]) if top_factors else "pm2_5, us_aqi, wind_speed_10m"

    advisory_text = None
    if agent_app is not None:
        try:
            with st.spinner("AI Agent chal raha hai..."):
                agent_res = agent_app.invoke({
                    "language": language,
                    "current_aqi": current_aqi,
                    "predicted_aqi": predicted_aqi,
                    "top_factors": factors_text,
                })
                if isinstance(agent_res, dict) and agent_res.get("advisory"):
                    advisory_text = agent_res["advisory"]
        except Exception as e:
            st.warning(f"Agent fallback use ho raha hai: {e}")

    if not advisory_text:
        if language == "Urdu":
            advisory_text = (
                f"Karachi ka mojooda AQI {current_aqi:.1f} hai aur agle 24 ghanton mein {predicted_aqi:.1f} "
                f"({get_aqi_status(predicted_aqi)}) mutawaqqe hai. Aham asar dalne walay عوامل: {factors_text}."
            )
        else:
            advisory_text = (
                f"Latest Karachi AQI is {current_aqi:.1f} with a 24h forecast of {predicted_aqi:.1f} "
                f"({get_aqi_status(predicted_aqi)}). Key drivers: {factors_text}."
            )

    left, right = st.columns([2, 1])
    with left:
        st.subheader(f"🤖 AI Health Advisory ({language})")
        st.info(advisory_text)

    with right:
        st.subheader("🔍 Top Feature Drivers")
        for feat_name, score_val in top_factors:
            st.markdown(f"- **{feat_name}**: {score_val:.1f}%")

    if shap is not None and bundle is not None:
        cols = [c for c in bundle["feature_cols"] if c in df.columns]
        X_last = df[cols].iloc[[-1]].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        try:
            explainer = shap.TreeExplainer(bundle["model"])
            sv = explainer(X_last)
            st.subheader("🧠 SHAP Explainability")
            shap.plots.waterfall(sv[0], show=False)
            st.pyplot(plt.gcf())
            plt.clf()
        except Exception:
            st.caption("Is model type ke liye SHAP TreeExplainer available nahi hai; upar Top Feature Drivers use kiye gaye hain.")

st.divider()

with st.expander("📊 Model Metrics & Feature Store Status"):
    aqi_metrics = metrics_data.get("target_aqi_24h", {})
    fg_info = sync_status.get("feature_group", {})
    m1, m2, m3 = st.columns(3)
    m1.metric("target_aqi_24h MAE", f"{aqi_metrics.get('mae', 'N/A')}")
    m2.metric("target_aqi_24h RMSE", f"{aqi_metrics.get('rmse', 'N/A')}")
    m3.metric("Feature Rows", f"{fg_info.get('rows', len(df))}")

    st.markdown(
        f"- **Feature Store Target:** `{fg_info.get('name', 'karachi_aqi_features')}` (v{fg_info.get('version', 3)})\n"
        f"- **Trained Targets Count:** `{len(metrics_data)}`\n"
        f"- **Predictions File:** `data/predictions_24h.csv`"
    )

if "time" in df.columns and "us_aqi" in df.columns:
    st.subheader("📈 Karachi Recent AQI Trend (Last 72 Hours)")
    chart_df = df.dropna(subset=["time"]).set_index("time")[["us_aqi"]].tail(72)
    st.line_chart(chart_df)