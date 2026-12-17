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

from src.agent import (
    app as agent_app,
    fetch_live_karachi_features,
    run_live_models,
    get_pkt_now,
)

st.set_page_config(page_title="AgentWeather - Karachi", page_icon="🌤️", layout="wide")

st.title("🌤️ AgentWeather: Karachi 24-Hour Weather & AQI Forecast")
st.caption("8-Target Live ML Forecasting (3 Model Families + Baseline) | 4-Agent LangGraph | Hopsworks Feature Store | Drift Monitoring")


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


@st.cache_data(ttl=1800)
def load_live_dataset() -> pd.DataFrame:
    return fetch_live_karachi_features()


@st.cache_data
def load_hist_dataset() -> pd.DataFrame:
    df = pd.read_csv("data/karachi_features.csv")
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
        df = df.sort_values("time").reset_index(drop=True)
    return df


@st.cache_resource
def load_aqi_bundle():
    bundle_path = "models/target_aqi_24h.joblib"
    if os.path.exists(bundle_path):
        return joblib.load(bundle_path)
    return None


def compute_top_factors(model, df: pd.DataFrame, feature_cols: list[str], target_col: str = "target_aqi_24h"):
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


live_df = load_live_dataset()
hist_df = load_hist_dataset()
bundle = load_aqi_bundle()

comp_df = pd.read_csv("models/model_comparison.csv") if os.path.exists("models/model_comparison.csv") else None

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
    run_btn = st.button("🔄 Run 4-Agent Forecast, Alerts & Weather Report", type="primary")

live_forecasts = run_live_models(live_df)
current_aqi = float(live_df["us_aqi"].iloc[-1]) if "us_aqi" in live_df.columns else 0.0
predicted_aqi = live_forecasts.get("target_aqi_24h", current_aqi)
latest_time_str = str(live_df["time"].iloc[-1]) if "time" in live_df.columns else get_pkt_now().strftime("%Y-%m-%d %H:%M")

delta = predicted_aqi - current_aqi

st.caption(f"Live Karachi Observation Time (PKT): **{latest_time_str}**")

col1, col2, col3 = st.columns(3)
col1.metric("Latest Karachi AQI", f"{current_aqi:.1f}")
col2.metric("Predicted AQI (24h Later)", f"{predicted_aqi:.1f}", f"{delta:+.1f}")
col3.metric("Status (24h)", get_aqi_status(predicted_aqi))

if live_forecasts:
    st.subheader("📋 Latest 24h Forecast Values (8 Targets)")
    rows = [{"Forecast Target": "time (PKT)", "Latest 24h Prediction": latest_time_str}]
    for k, v in live_forecasts.items():
        rows.append({"Forecast Target": k, "Latest 24h Prediction": v})
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

if run_btn:
    top_factors = compute_top_factors(bundle["model"], hist_df, bundle["feature_cols"]) if bundle else []
    factors_text = ", ".join([f"{k} ({v:.1f}%)" for k, v in top_factors]) if top_factors else "pm2_5, us_aqi, wind_speed_10m"

    agent_res = {}
    try:
        with st.spinner("Running 4-Agent LangGraph on Live Karachi Data (Forecast -> Alert -> Report -> Drift)..."):
            agent_res = agent_app.invoke({"language": language})
    except Exception as e:
        st.warning(f"Using fallback advisory: {e}")

    advisory_text = agent_res.get("advisory") or (
        f"Latest Karachi AQI is {current_aqi:.1f} with a 24h forecast of {predicted_aqi:.1f} "
        f"({get_aqi_status(predicted_aqi)}). Key drivers: {factors_text}."
    )
    weather_report = agent_res.get("weather_report", "")
    alerts = agent_res.get("alerts", [])
    retrain_triggered = agent_res.get("retrain_triggered", False)

    if alerts:
        st.subheader("🚨 Active Rule-Based Alerts")
        for a in alerts:
            lvl = a.get("level", "LOW")
            msg = f"**{a.get('metric', 'Metric')} ({lvl}):** {a.get('message', '')}"
            if lvl == "HIGH":
                st.error(msg)
            elif lvl == "MODERATE":
                st.warning(msg)
            else:
                st.success(msg)

    left, right = st.columns([2, 1])
    with left:
        st.subheader(f"🤖 Alert Agent — Health Advisory ({language})")
        st.info(advisory_text)

        if weather_report:
            st.subheader(f"📺 Weather Report Agent — Broadcast ({language})")
            st.success(weather_report)

    with right:
        st.subheader("🔍 Top Feature Drivers")
        for feat_name, score_val in top_factors:
            st.markdown(f"- **{feat_name}**: {score_val:.1f}%")

        st.subheader("📡 Drift Agent Status")
        if retrain_triggered:
            st.warning("Drift detected -> Retrain flag triggered (logged in drift_log.csv)")
        else:
            st.success("No critical drift detected -> Monitoring normally")

    if shap is not None and bundle is not None:
        cols = [c for c in bundle["feature_cols"] if c in live_df.columns]
        X_last = live_df[cols].iloc[[-1]].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        try:
            explainer = shap.TreeExplainer(bundle["model"])
            sv = explainer(X_last)
            st.subheader("🧠 SHAP Explainability")
            shap.plots.waterfall(sv[0], show=False)
            st.pyplot(plt.gcf())
            plt.clf()
        except Exception:
            st.caption("SHAP TreeExplainer applies to tree-based models; permutation-based Top Feature Drivers are displayed above.")

st.divider()

with st.expander("📊 Model Comparison (3 Families + Naive Baseline) & Feature Store", expanded=True):
    aqi_metrics = metrics_data.get("target_aqi_24h", {})
    fg_info = sync_status.get("feature_group", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("AQI Best Model", f"{aqi_metrics.get('best_model', 'N/A')}")
    m2.metric("AQI RMSE", f"{aqi_metrics.get('rmse', 'N/A')}")
    m3.metric("Baseline RMSE", f"{aqi_metrics.get('baseline_rmse', 'N/A')}")
    m4.metric("Feature Rows", f"{fg_info.get('rows', len(hist_df))}")

    if comp_df is not None and len(comp_df) > 0:
        st.dataframe(comp_df, use_container_width=True)

with st.expander("🗂️ Operational Logs (Forecast Ledger, Agent Call Log, Drift Log)"):
    tab1, tab2, tab3 = st.tabs(["Forecast Ledger", "Agent Call Log", "Drift Log"])
    with tab1:
        if os.path.exists("data/forecast_ledger.csv"):
            st.dataframe(pd.read_csv("data/forecast_ledger.csv").tail(20), use_container_width=True)
        else:
            st.info("No Forecast Ledger entries yet. Click the button above to run.")
    with tab2:
        if os.path.exists("data/agent_call_log.csv"):
            st.dataframe(pd.read_csv("data/agent_call_log.csv").tail(20), use_container_width=True)
        else:
            st.info("No Agent Call Log entries yet. Click the button above to run.")
    with tab3:
        if os.path.exists("data/drift_log.csv"):
            st.dataframe(pd.read_csv("data/drift_log.csv").tail(20), use_container_width=True)
        else:
            st.info("No Drift Log entries yet. Click the button above to run.")

if "time" in live_df.columns and "us_aqi" in live_df.columns:
    st.subheader("📈 Karachi Recent AQI Trend (Live Last 72 Hours)")
    chart_df = live_df.dropna(subset=["time"]).set_index("time")[["us_aqi"]].tail(72)
    st.line_chart(chart_df)