import os
import json
import time
from datetime import datetime, timezone
from typing import TypedDict, List, Dict, Any

import numpy as np
import pandas as pd
import joblib
import shap
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

load_dotenv()

LEDGER_PATH = "data/forecast_ledger.csv"
CALL_LOG_PATH = "data/agent_call_log.csv"
DRIFT_LOG_PATH = "data/drift_log.csv"


class AgentState(TypedDict, total=False):
    language: str
    current_aqi: float
    predicted_aqi: float
    top_factors: str
    forecasts: Dict[str, float]
    alerts: List[Dict[str, str]]
    advisory: str
    weather_report: str
    drift_events: List[Dict[str, Any]]
    retrain_triggered: bool


def _append_csv(path: str, rows: List[Dict[str, Any]]):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df_new = pd.DataFrame(rows)
    header = not os.path.exists(path)
    df_new.to_csv(path, mode="a", header=header, index=False)


def _call_llm_with_log(agent_name: str, prompt: str, fallback_text: str) -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    now_iso = datetime.now(timezone.utc).isoformat()
    start_t = time.time()

    if not api_key:
        _append_csv(CALL_LOG_PATH, [{
            "timestamp": now_iso,
            "agent": agent_name,
            "status": "fallback_no_key",
            "latency_ms": 0.0,
            "prompt_preview": prompt[:150].replace("\n", " "),
            "response_preview": fallback_text[:150].replace("\n", " "),
            "error": "GROQ_API_KEY not set",
        }])
        return fallback_text

    try:
        llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.3, api_key=api_key)
        resp = llm.invoke(prompt)
        latency = round((time.time() - start_t) * 1000, 1)
        text = resp.content.strip()
        _append_csv(CALL_LOG_PATH, [{
            "timestamp": now_iso,
            "agent": agent_name,
            "status": "success",
            "latency_ms": latency,
            "prompt_preview": prompt[:150].replace("\n", " "),
            "response_preview": text[:150].replace("\n", " "),
            "error": "",
        }])
        return text
    except Exception as e:
        latency = round((time.time() - start_t) * 1000, 1)
        _append_csv(CALL_LOG_PATH, [{
            "timestamp": now_iso,
            "agent": agent_name,
            "status": "failed",
            "latency_ms": latency,
            "prompt_preview": prompt[:150].replace("\n", " "),
            "response_preview": fallback_text[:150].replace("\n", " "),
            "error": str(e)[:200],
        }])
        return fallback_text


# 1. FORECAST AGENT
def forecast_agent(state: AgentState):
    bundle_path = "models/target_aqi_24h.joblib"
    if not os.path.exists(bundle_path):
        raise FileNotFoundError(f"'{bundle_path}' not found. Run src/train.py first.")

    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

    df = pd.read_csv("data/karachi_features.csv")
    if "time" in df.columns:
        df = df.sort_values("time").reset_index(drop=True)

    valid_cols = [c for c in feature_cols if c in df.columns]
    latest_row = df[valid_cols].iloc[[-1]].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    current_aqi = float(df["us_aqi"].iloc[-1]) if "us_aqi" in df.columns else 0.0

    forecasts: Dict[str, float] = {}
    preds_path = "data/predictions_24h.csv"
    if os.path.exists(preds_path):
        preds_df = pd.read_csv(preds_path)
        if len(preds_df) > 0:
            last_pred = preds_df.iloc[-1]
            for col in preds_df.columns:
                if col.startswith("pred_"):
                    val = float(last_pred[col])
                    if any(k in col for k in ["aqi", "precip", "rain_prob", "humidity", "uv", "wind_speed"]):
                        val = max(0.0, val)
                    forecasts[col.replace("pred_", "")] = round(val, 2)

    predicted_aqi = forecasts.get("target_aqi_24h", max(0.0, float(model.predict(latest_row)[0])))
    forecasts["target_aqi_24h"] = round(predicted_aqi, 2)

    # Log to Forecast Ledger
    now_iso = datetime.now(timezone.utc).isoformat()
    ledger_rows = [
        {"timestamp": now_iso, "metric": k, "forecast_24h": v}
        for k, v in forecasts.items()
    ]
    _append_csv(LEDGER_PATH, ledger_rows)

    # Per-prediction SHAP values
    try:
        explainer = shap.TreeExplainer(model)
        shap_vals = np.array(explainer.shap_values(latest_row)).flatten()
        shap_series = pd.Series(shap_vals, index=valid_cols)
        top_3 = shap_series.reindex(shap_series.abs().sort_values(ascending=False).index).head(3)
        formatted = [
            f"{feat}={float(latest_row[feat].iloc[0]):.1f} ({'+' if imp >= 0 else ''}{imp:.1f} AQI impact)"
            for feat, imp in top_3.items()
        ]
        top_factors = ", ".join(formatted)
    except Exception:
        top_factors = "us_aqi, wind_speed_10m_roll_mean_24h, pm2_5"

    return {
        "current_aqi": current_aqi,
        "predicted_aqi": predicted_aqi,
        "top_factors": top_factors,
        "forecasts": forecasts,
    }


# 2. ALERT AGENT (Fixed Rules + LLM Advisory with Fallback)
def alert_agent(state: AgentState):
    f = state.get("forecasts", {})
    language = state.get("language", "English")
    current_aqi = state["current_aqi"]
    predicted_aqi = state["predicted_aqi"]
    top_factors = state["top_factors"]

    alerts: List[Dict[str, str]] = []

    def add_alert(metric: str, level: str, msg: str):
        alerts.append({"metric": metric, "level": level, "message": msg})

    if predicted_aqi >= 150:
        add_alert("AQI", "HIGH", f"Unhealthy air quality forecasted (AQI {predicted_aqi:.1f}).")
    elif predicted_aqi >= 100:
        add_alert("AQI", "MODERATE", f"Sensitive groups alert (AQI {predicted_aqi:.1f}).")

    temp = f.get("target_temp_24h", 0.0)
    if temp >= 40:
        add_alert("Temperature", "HIGH", f"Extreme heatwave risk ({temp:.1f} C).")
    elif temp >= 36:
        add_alert("Temperature", "MODERATE", f"High heat advisory ({temp:.1f} C).")

    hum = f.get("target_humidity_24h", 0.0)
    if hum >= 80:
        add_alert("Humidity", "MODERATE", f"High humidity ({hum:.1f}%), feels muggy.")

    precip = f.get("target_precip_24h", 0.0)
    rain_prob = f.get("target_rain_prob_24h", 0.0)
    if precip >= 10 or rain_prob >= 70:
        add_alert("Precipitation", "MODERATE", f"Rain expected ({precip:.1f} mm, {rain_prob:.0f}% chance).")

    uv = f.get("target_uv_24h", 0.0)
    if uv >= 8:
        add_alert("UV Index", "HIGH", f"Very high UV index ({uv:.1f}). Avoid midday sun.")

    wind = f.get("target_wind_speed_24h", 0.0)
    if wind >= 30:
        add_alert("Wind", "MODERATE", f"Strong winds forecasted ({wind:.1f} km/h).")

    if not alerts:
        add_alert("All Metrics", "LOW", "No hazardous weather or air quality thresholds crossed.")

    alert_summary = "; ".join([f"{a['metric']} ({a['level']}): {a['message']}" for a in alerts])

    lang_instruction = (
        "Write the entire response ONLY in clear, natural Urdu script."
        if language == "Urdu"
        else "Write the response in clear, concise English."
    )

    prompt = f"""
You are the Alert Agent for AgentWeather (Karachi, Pakistan).
Current AQI: {current_aqi:.1f} | 24h Forecast AQI: {predicted_aqi:.1f}
Top SHAP Drivers: {top_factors}
Rule-Based Alerts: {alert_summary}

Instructions:
- {lang_instruction}
- Write 1 short sentence explaining WHY the AQI is at this level using the SHAP drivers.
- Then write 3 concise bullet points targeted at: (1) General Public, (2) Sensitive Groups, (3) Outdoor Workers.
"""

    fallback = (
        f"Current Karachi AQI is {current_aqi:.1f} and forecasted at {predicted_aqi:.1f} in 24h "
        f"(drivers: {top_factors}). Active alerts: {alert_summary}\n"
        "- General Public: Limit prolonged outdoor exertion during peak hours.\n"
        "- Sensitive Groups: Keep inhalers/medication handy and wear a mask outdoors.\n"
        "- Outdoor Workers: Take shaded hydration breaks and use N95/dust masks."
    )

    advisory = _call_llm_with_log("AlertAgent", prompt, fallback)
    return {"alerts": alerts, "advisory": advisory}


# 3. WEATHER REPORT AGENT (News-Style Broadcast)
def weather_report_agent(state: AgentState):
    f = state.get("forecasts", {})
    alerts = state.get("alerts", [])
    language = state.get("language", "English")
    alert_text = "; ".join([f"{a['metric']}: {a['message']}" for a in alerts])

    lang_instruction = (
        "Write a short news-style weather bulletin in natural Urdu script."
        if language == "Urdu"
        else "Write a crisp 1-paragraph news-style weather bulletin in English."
    )

    prompt = f"""
You are the Weather Report Agent for Karachi, Pakistan.
24-Hour Forecast Metrics: {json.dumps(f)}
Active Alerts: {alert_text}

Instructions:
- {lang_instruction}
- Mention AQI, temperature, humidity, wind, UV, and rain outlook clearly like a TV weather anchor.
"""

    fallback = (
        f"Karachi 24-Hour Weather Bulletin: Air quality is projected at AQI {f.get('target_aqi_24h', 0):.1f}, "
        f"with temperatures near {f.get('target_temp_24h', 0):.1f}°C and humidity around {f.get('target_humidity_24h', 0):.0f}%. "
        f"Winds are expected near {f.get('target_wind_speed_24h', 0):.1f} km/h, UV index at {f.get('target_uv_24h', 0):.1f}, "
        f"and rain probability at {f.get('target_rain_prob_24h', 0):.0f}%. Alerts: {alert_text}"
    )

    report = _call_llm_with_log("WeatherReportAgent", prompt, fallback)
    return {"weather_report": report}


# 4. DRIFT AGENT (Data Drift + Model Drift)
def drift_agent(state: AgentState):
    df = pd.read_csv("data/karachi_features.csv")
    now_iso = datetime.now(timezone.utc).isoformat()
    drift_events: List[Dict[str, Any]] = []
    retrain_triggered = False

    # Data drift: compare last 24h mean vs historical mean (z-score > 2.0)
    for col in ["us_aqi", "temperature_2m", "relative_humidity_2m"]:
        if col in df.columns and len(df) > 48:
            hist = df[col].iloc[:-24].dropna()
            recent = df[col].iloc[-24:].dropna()
            std = float(hist.std()) if float(hist.std()) > 1e-6 else 1.0
            z_score = abs(float(recent.mean()) - float(hist.mean())) / std
            threshold = 2.0
            action = "trigger_retrain" if z_score > threshold else "monitor"
            if z_score > threshold:
                retrain_triggered = True
            drift_events.append({
                "timestamp": now_iso,
                "metric": col,
                "drift_type": "data_drift_zscore",
                "score": round(z_score, 3),
                "threshold": threshold,
                "action_taken": action,
            })

    # Model drift: compare latest AQI shift vs validation MAE in models/metrics.json
    val_mae = 15.0
    if os.path.exists("models/metrics.json"):
        try:
            with open("models/metrics.json", "r", encoding="utf-8") as mf:
                m = json.load(mf)
                val_mae = float(m.get("target_aqi_24h", {}).get("mae", 15.0))
        except Exception:
            pass

    recent_error_proxy = abs(state.get("predicted_aqi", 0.0) - state.get("current_aqi", 0.0))
    model_threshold = round(val_mae * 2.5, 2)
    model_action = "trigger_retrain" if recent_error_proxy > model_threshold else "monitor"
    if recent_error_proxy > model_threshold:
        retrain_triggered = True

    drift_events.append({
        "timestamp": now_iso,
        "metric": "target_aqi_24h",
        "drift_type": "model_drift_error_proxy",
        "score": round(recent_error_proxy, 2),
        "threshold": model_threshold,
        "action_taken": model_action,
    })

    _append_csv(DRIFT_LOG_PATH, drift_events)
    return {"drift_events": drift_events, "retrain_triggered": retrain_triggered}


# Build 4-Agent LangGraph
graph = StateGraph(AgentState)
graph.add_node("forecast_agent", forecast_agent)
graph.add_node("alert_agent", alert_agent)
graph.add_node("weather_report_agent", weather_report_agent)
graph.add_node("drift_agent", drift_agent)

graph.add_edge(START, "forecast_agent")
graph.add_edge("forecast_agent", "alert_agent")
graph.add_edge("alert_agent", "weather_report_agent")
graph.add_edge("weather_report_agent", "drift_agent")
graph.add_edge("drift_agent", END)

app = graph.compile()

if __name__ == "__main__":
    print("Running 4-Agent LangGraph...\n")
    result = app.invoke({"language": "English"})
    print(f"Current AQI: {result['current_aqi']:.1f} | 24h Forecast AQI: {result['predicted_aqi']:.1f}")
    print(f"Alerts Count: {len(result['alerts'])} | Retrain Triggered: {result['retrain_triggered']}")
    print("\n--- Weather Report ---")
    print(result["weather_report"])