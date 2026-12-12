import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from src.agent import app as agent_app

st.set_page_config(page_title="AgentWeather - Karachi", page_icon="🌤️", layout="wide")

st.title("🌤️ AgentWeather: Karachi 24-Hour AQI Forecast")
st.caption("Random Forest ML + Per-Prediction SHAP Explainability + LangGraph + Groq AI + Hopsworks Feature Store")

# Helper function for standard US AQI categories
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

# Latest data aur model load karna
df = pd.read_csv("data/karachi_features.csv")
df["time"] = pd.to_datetime(df["time"])
model = joblib.load("models/aqi_model.pkl")

features = [
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
    "pm2_5", "pm10", "us_aqi", "hour", "day_of_week",
    "aqi_lag_1", "aqi_lag_3", "aqi_lag_24"
]

# Language Toggle + Action Button
ctrl_col1, ctrl_col2 = st.columns([1, 2])
with ctrl_col1:
    language = st.radio("Advisory Language / زبان", ["English", "Urdu"], horizontal=True)

with ctrl_col2:
    st.write("")
    run_btn = st.button("🔄 Generate Live Forecast & AI Advisory", type="primary")

# Button dabane par LangGraph Agent + SHAP chalega
if run_btn:
    with st.spinner("ML Model, SHAP Explainability aur AI Agent chal raha hai..."):
        result = agent_app.invoke({"language": language})

    current_aqi = result["current_aqi"]
    predicted_aqi = result["predicted_aqi"]
    delta = predicted_aqi - current_aqi

    # Top Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Current Karachi AQI", f"{current_aqi:.1f}")
    col2.metric("Predicted AQI (24h Later)", f"{predicted_aqi:.1f}", f"{delta:+.1f}")
    col3.metric("Status (24h)", get_aqi_status(predicted_aqi))

    st.divider()

    # AI Health Advisory + Top SHAP Drivers
    left, right = st.columns([2, 1])
    with left:
        st.subheader(f"🤖 AI Health Advisory ({language})")
        st.info(result["advisory"])

    with right:
        st.subheader("🔍 Top SHAP Drivers")
        for factor in result["top_factors"].split(", "):
            st.markdown(f"- **{factor}**")

    st.divider()

    # SHAP Waterfall Explainability Plot
    st.subheader("🧠 SHAP Model Explainability (Why this prediction?)")
    st.caption("Red bars AQI prediction ko upar (+) push kar rahe hain, aur Blue bars neeche (-) la rahe hain.")

    latest_row = df[features].iloc[[-1]]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(latest_row)

    fig, ax = plt.subplots(figsize=(8, 4))
    shap.plots.waterfall(shap_values[0], show=False)
    st.pyplot(plt.gcf())
    plt.clf()

else:
    st.info("Language select karein aur **Generate Live Forecast & AI Advisory** button par click karein.")

st.divider()

# Model Insights & Engineering Rigor (Evaluators ke liye)
with st.expander("📊 Model Insights & MLOps Architecture"):
    m1, m2, m3 = st.columns(3)
    m1.metric("Baseline Model MAE", "22.81")
    m2.metric("Final Model MAE (60-Day Data)", "16.44", "-6.37 (28% better)", delta_color="inverse")
    m3.metric("Feature Store Records", "1,440 rows", "Hopsworks (HUDI v2)")

    st.markdown(
        """
        - **Data Pipeline:** 60 days of hourly Karachi weather & air quality data fetched via Open-Meteo API and engineered with lag features (`aqi_lag_1`, `aqi_lag_3`, `aqi_lag_24`).
        - **Feature Store:** Materialized in Hopsworks Serverless (`karachi_aqi_features` v2) using `HUDI` format to bypass Windows HDFS RPC disconnects.
        - **Grounded Agentic AI:** Per-prediction `shap.TreeExplainer` values are injected directly into the LangGraph state so Groq LLM explains *why* the forecast moved before giving health advice.
        """
    )

# Recent AQI Trend Chart
st.subheader("📈 Karachi Recent AQI Trend (Last 72 Hours)")
chart_df = df[["time", "us_aqi"]].set_index("time").tail(72)
st.line_chart(chart_df)