import os
import sys
import json
import time
import glob
import subprocess
import urllib.request
from datetime import datetime, timezone, timedelta
from typing import TypedDict, List, Dict, Any

import numpy as np
import pandas as pd
import joblib
import shap
from scipy.stats import ks_2samp
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

LEDGER_PATH = "data/forecast_ledger.csv"
CALL_LOG_PATH = "data/agent_call_log.csv"
DRIFT_LOG_PATH = "data/drift_log.csv"
STATE_PATH = "data/agent_state.json"

PKT = timezone(timedelta(hours=5))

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


def get_pkt_now() -> datetime:
    return datetime.now(PKT)


def get_pkt_greeting(now_pkt: datetime) -> str:
    h = now_pkt.hour
    if 5 <= h < 12:
        return "Good morning"
    elif 12 <= h < 17:
        return "Good afternoon"
    return "Good evening"


def fetch_live_karachi_features() -> pd.DataFrame:
    """Fetch last 72h live Karachi weather + AQI from Open-Meteo and compute features."""
    weather_url = (
        "https://api.open-meteo.com/v1/forecast"
        "?latitude=24.8607&longitude=67.0011"
        "&hourly=temperature_2m,relative_humidity_2m,precipitation,"
        "precipitation_probability,uv_index,wind_speed_10m,wind_direction_10m"
        "&past_days=3&forecast_days=1&timezone=Asia%2FKarachi"
    )
    aqi_url = (
        "https://air-quality-api.open-meteo.com/v1/air-quality"
        "?latitude=24.8607&longitude=67.0011"
        "&hourly=us_aqi,pm2_5,pm10"
        "&past_days=3&forecast_days=1&timezone=Asia%2FKarachi"
    )
    try:
        with urllib.request.urlopen(weather_url, timeout=10) as r:
            w_data = json.loads(r.read().decode("utf-8"))["hourly"]
        with urllib.request.urlopen(aqi_url, timeout=10) as r:
            a_data = json.loads(r.read().decode("utf-8"))["hourly"]

        df_w = pd.DataFrame(w_data)
        df_a = pd.DataFrame(a_data)
        df = pd.merge(df_w, df_a, on="time", how="inner")
        df["time"] = pd.to_datetime(df["time"])

        now_pkt_naive = get_pkt_now().replace(tzinfo=None)
        df = df[df["time"] <= now_pkt_naive].sort_values("time").drop_duplicates("time").reset_index(drop=True)

        num_cols = df.select_dtypes(include="number").columns
        df[num_cols] = df[num_cols].ffill().bfill().fillna(0.0)

        df["hour"] = df["time"].dt.hour
        df["day"] = df["time"].dt.day
        df["month"] = df["time"].dt.month
        df["day_of_week"] = df["time"].dt.dayofweek

        for col in CORE_METRICS:
            if col not in df.columns:
                continue
            df[f"{col}_lag_1"] = df[col].shift(1)
            df[f"{col}_lag_3"] = df[col].shift(3)
            df[f"{col}_lag_24"] = df[col].shift(24)
            df[f"{col}_diff_1h"] = df[col] - df[f"{col}_lag_1"]
            df[f"{col}_roll_mean_6h"] = df[col].rolling(window=6, min_periods=1).mean()
            df[f"{col}_roll_mean_24h"] = df[col].rolling(window=24, min_periods=1).mean()

        df = df.ffill().bfill().fillna(0.0)
        if len(df) >= 24:
            return df
    except Exception:
        pass

    # Fallback to local CSV if offline
    df = pd.read_csv("data/karachi_features.csv")
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
        df = df.sort_values("time").reset_index(drop=True)
    return df


def run_live_models(df: pd.DataFrame) -> Dict[str, float]:
    forecasts: Dict[str, float] = {}
    for model_path in sorted(glob.glob("models/target_*.joblib")):
        target_name = os.path.basename(model_path).replace(".joblib", "")
        try:
            bundle = joblib.load(model_path)
            cols = [c for c in bundle["feature_cols"] if c in df.columns]
            X_last = df[cols].iloc[[-1]].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            val = float(bundle["model"].predict(X_last)[0])
            if any(k in target_name for k in ["aqi", "precip", "rain_prob", "humidity", "uv", "wind_speed"]):
                val = max(0.0, val)
            if "humidity" in target_name or "rain_prob" in target_name:
                val = min(100.0, val)
            forecasts[target_name] = round(val, 2)
        except Exception:
            continue
    return forecasts


class AgentState(TypedDict, total=False):
    language: str
    run_id: str
    data_time: str
    current_aqi: float
    predicted_aqi: float
    top_factors: str
    forecasts: Dict[str, float]
    alerts: List[Dict[str, str]]
    advisory: str
    weather_report: str
    drift_events: List[Dict[str, Any]]
    retrain_triggered: bool
    retrain_status: str


def _append_csv(path: str, rows: List[Dict[str, Any]]):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df_new = pd.DataFrame(rows)
    header = not os.path.exists(path)
    df_new.to_csv(path, mode="a", header=header, index=False)


def _save_persistent_state(state: Dict[str, Any]):
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, default=str)


def _sync_ledger_to_hopsworks(rows: List[Dict[str, Any]]):
    api_key = os.getenv("HOPSWORKS_API_KEY", "").strip()
    if os.getenv("SYNC_HOPSWORKS_LIVE", "false").lower() != "true" or not api_key or not rows:
        return
    try:
        import hopsworks
        project = hopsworks.login(api_key_value=api_key)
        fs = project.get_feature_store()
        fg = fs.get_or_create_feature_group(
            name="agentweather_forecast_ledger",
            version=1,
            primary_key=["timestamp", "metric"],
            description="24h forecast ledger from AgentWeather",
        )
        fg.insert(pd.DataFrame(rows), write_options={"wait_for_job": False})
    except Exception:
        pass


def _call_llm_with_log(agent_name: str, prompt: str, fallback_text: str) -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    now_iso = get_pkt_now().isoformat()
    start_t = time.time()

    if not api_key:
        _append_csv(CALL_LOG_PATH, [{
            "timestamp": now_iso,
            "agent": agent_name,
            "status": "fallback_no_key",
            "latency_ms": 0.0,
            "prompt": prompt,
            "response": fallback_text,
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
            "prompt": prompt,
            "response": text,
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
            "prompt": prompt,
            "response": fallback_text,
            "error": str(e),
        }])
        return fallback_text


# 1. FORECAST AGENT (Live Open-Meteo + Live Multi-Model Inference)
def forecast_agent(state: AgentState):
    df = fetch_live_karachi_features()
    current_aqi = float(df["us_aqi"].iloc[-1]) if "us_aqi" in df.columns else 0.0
    data_time = str(df["time"].iloc[-1]) if "time" in df.columns else get_pkt_now().strftime("%Y-%m-%d %H:%M")

    forecasts = run_live_models(df)
    predicted_aqi = forecasts.get("target_aqi_24h", current_aqi)

    now_iso = get_pkt_now().isoformat()
    ledger_rows = [
        {"timestamp": now_iso, "metric": k, "forecast_24h": v}
        for k, v in forecasts.items()
    ]
    _append_csv(LEDGER_PATH, ledger_rows)
    _sync_ledger_to_hopsworks(ledger_rows)

    top_factors = "us_aqi, wind_speed_10m_roll_mean_24h, pm2_5"
    aqi_path = "models/target_aqi_24h.joblib"
    if os.path.exists(aqi_path):
        try:
            aqi_bundle = joblib.load(aqi_path)
            valid_cols = [c for c in aqi_bundle["feature_cols"] if c in df.columns]
            latest_row = df[valid_cols].iloc[[-1]].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            explainer = shap.TreeExplainer(aqi_bundle["model"])
            shap_vals = np.array(explainer.shap_values(latest_row)).flatten()
            shap_series = pd.Series(shap_vals, index=valid_cols)
            top_3 = shap_series.reindex(shap_series.abs().sort_values(ascending=False).index).head(3)
            top_factors = ", ".join([
                f"{feat}={float(latest_row[feat].iloc[0]):.1f} ({'+' if imp >= 0 else ''}{imp:.1f} AQI impact)"
                for feat, imp in top_3.items()
            ])
        except Exception:
            pass

    return {
        "run_id": now_iso,
        "data_time": data_time,
        "current_aqi": current_aqi,
        "predicted_aqi": predicted_aqi,
        "top_factors": top_factors,
        "forecasts": forecasts,
    }


# 2. ALERT AGENT
def alert_agent(state: AgentState):
    f = state.get("forecasts", {})
    language = state.get("language", "English")
    current_aqi = state["current_aqi"]
    predicted_aqi = state["predicted_aqi"]
    top_factors = state["top_factors"]

    alerts: List[Dict[str, str]] = []

    def add_alert(metric: str, level: str, msg: str):
        alerts.append({"metric": metric, "level": level, "message": msg})

    if predicted_aqi >= 200:
        add_alert("AQI", "HIGH", f"Very unhealthy air quality forecasted (AQI {predicted_aqi:.1f}).")
    elif predicted_aqi >= 150:
        add_alert("AQI", "HIGH", f"Unhealthy air quality forecasted (AQI {predicted_aqi:.1f}).")
    elif predicted_aqi >= 100:
        add_alert("AQI", "MODERATE", f"Sensitive groups alert (AQI {predicted_aqi:.1f}).")

    temp = f.get("target_temp_24h", 0.0)
    if temp >= 40:
        add_alert("Temperature", "HIGH", f"Extreme heatwave risk ({temp:.1f}°C).")
    elif temp >= 36:
        add_alert("Temperature", "MODERATE", f"High heat advisory ({temp:.1f}°C).")
    elif temp <= 10:
        add_alert("Temperature", "MODERATE", f"Cold weather advisory ({temp:.1f}°C).")

    hum = f.get("target_humidity_24h", 0.0)
    if hum >= 85:
        add_alert("Humidity", "HIGH", f"Oppressive humidity ({hum:.1f}%), heat-stress risk.")
    elif hum >= 75:
        add_alert("Humidity", "MODERATE", f"High humidity ({hum:.1f}%), muggy conditions.")

    precip = f.get("target_precip_24h", 0.0)
    rain_prob = f.get("target_rain_prob_24h", 0.0)
    if precip >= 25 or rain_prob >= 85:
        add_alert("Precipitation", "HIGH", f"Heavy rain risk ({precip:.1f} mm, {rain_prob:.0f}% chance).")
    elif precip >= 5 or rain_prob >= 60:
        add_alert("Precipitation", "MODERATE", f"Rain expected ({precip:.1f} mm, {rain_prob:.0f}% chance).")

    uv = f.get("target_uv_24h", 0.0)
    if uv >= 8:
        add_alert("UV Index", "HIGH", f"Very high UV index ({uv:.1f}). Avoid midday sun.")
    elif uv >= 6:
        add_alert("UV Index", "MODERATE", f"High UV index ({uv:.1f}). Use sun protection.")

    wind = f.get("target_wind_speed_24h", 0.0)
    if wind >= 45:
        add_alert("Wind", "HIGH", f"Gale-force wind advisory ({wind:.1f} km/h).")
    elif wind >= 30:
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
Current Karachi Time (PKT): {get_pkt_now().strftime('%Y-%m-%d %I:%M %p PKT')}
Current AQI: {current_aqi:.1f} | 24h Forecast AQI: {predicted_aqi:.1f}
Top Drivers: {top_factors}
Rule-Based Alerts: {alert_summary}

Instructions:
- {lang_instruction}
- Write 1 short sentence explaining WHY the AQI is at this level using the drivers.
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


# 3. WEATHER REPORT AGENT (Dynamic PKT Greeting)
def weather_report_agent(state: AgentState):
    f = state.get("forecasts", {})
    alerts = state.get("alerts", [])
    language = state.get("language", "English")
    alert_text = "; ".join([f"{a['metric']}: {a['message']}" for a in alerts])

    now_pkt = get_pkt_now()
    greeting = get_pkt_greeting(now_pkt)
    time_str = now_pkt.strftime("%A, %d %B %Y, %I:%M %p PKT")

    lang_instruction = (
        "Write a short news-style weather bulletin in natural Urdu script matching the current time of day."
        if language == "Urdu"
        else f"Write a crisp 1-paragraph news-style weather bulletin in English. Start with '{greeting}, Karachi'."
    )

    prompt = f"""
You are the Weather Report Agent for Karachi, Pakistan.
Current Local Time: {time_str}
24-Hour Forecast Metrics: {json.dumps(f)}
Active Alerts: {alert_text}

Instructions:
- {lang_instruction}
- Mention AQI, temperature, humidity, wind, UV, and rain outlook clearly like a TV weather anchor.
"""

    fallback = (
        f"{greeting}, Karachi ({time_str}): Air quality is projected at AQI {f.get('target_aqi_24h', 0):.1f}, "
        f"with temperatures near {f.get('target_temp_24h', 0):.1f}°C and humidity around {f.get('target_humidity_24h', 0):.0f}%. "
        f"Winds are expected near {f.get('target_wind_speed_24h', 0):.1f} km/h, UV index at {f.get('target_uv_24h', 0):.1f}, "
        f"and rain probability at {f.get('target_rain_prob_24h', 0):.0f}%. Alerts: {alert_text}"
    )

    report = _call_llm_with_log("WeatherReportAgent", prompt, fallback)
    return {"weather_report": report}


# 4. DRIFT AGENT
def drift_agent(state: AgentState):
    hist_df = pd.read_csv("data/karachi_features.csv")
    live_df = fetch_live_karachi_features()
    now_iso = get_pkt_now().isoformat()
    drift_events: List[Dict[str, Any]] = []
    retrain_triggered = False

    for col in ["us_aqi", "temperature_2m", "relative_humidity_2m"]:
        if col in hist_df.columns and col in live_df.columns and len(live_df) >= 12:
            hist = hist_df[col].dropna()
            recent = live_df[col].tail(24).dropna()
            std = float(hist.std()) if float(hist.std()) > 1e-6 else 1.0
            z_score = abs(float(recent.mean()) - float(hist.mean())) / std
            ks_stat, ks_p = ks_2samp(hist, recent)

            is_drifted = (z_score > 2.0) or (ks_p < 0.01 and ks_stat > 0.35)
            action = "trigger_retrain" if is_drifted else "monitor"
            if is_drifted:
                retrain_triggered = True
            drift_events.append({
                "timestamp": now_iso,
                "metric": col,
                "drift_type": "data_drift_zscore_ks",
                "score": round(z_score, 3),
                "ks_stat": round(float(ks_stat), 3),
                "ks_pvalue": round(float(ks_p), 5),
                "threshold": 2.0,
                "action_taken": action,
            })

    val_mae = 22.1
    if os.path.exists("models/metrics.json"):
        try:
            with open("models/metrics.json", "r", encoding="utf-8") as mf:
                m = json.load(mf)
                val_mae = float(m.get("target_aqi_24h", {}).get("mae", 22.1))
        except Exception:
            pass

    observed_aqi = state.get("current_aqi", 0.0)
    prior_forecast = state.get("predicted_aqi", observed_aqi)
    drift_mode = "model_drift_error_proxy"

    if os.path.exists(LEDGER_PATH):
        try:
            ldf = pd.read_csv(LEDGER_PATH)
            aqi_hist = ldf[ldf["metric"] == "target_aqi_24h"]
            if len(aqi_hist) >= 2:
                prior_forecast = float(aqi_hist.iloc[-2]["forecast_24h"])
                drift_mode = "model_drift_ledger_vs_observed"
        except Exception:
            pass

    abs_err = abs(prior_forecast - observed_aqi)
    model_threshold = round(val_mae * 2.5, 2)
    model_action = "trigger_retrain" if abs_err > model_threshold else "monitor"
    if abs_err > model_threshold:
        retrain_triggered = True

    drift_events.append({
        "timestamp": now_iso,
        "metric": "target_aqi_24h",
        "drift_type": drift_mode,
        "score": round(abs_err, 2),
        "ks_stat": None,
        "ks_pvalue": None,
        "threshold": model_threshold,
        "action_taken": model_action,
    })

    _append_csv(DRIFT_LOG_PATH, drift_events)

    retrain_status = "not_needed"
    if retrain_triggered and os.path.exists("src/train.py"):
        if os.getenv("AUTO_RETRAIN", "false").lower() == "true":
            try:
                subprocess.Popen([sys.executable, "src/train.py"])
                retrain_status = "retrain_process_started"
            except Exception as e:
                retrain_status = f"retrain_failed: {e}"
        else:
            retrain_status = "flagged_for_retrain (set AUTO_RETRAIN=true to auto-spawn)"

    final_snapshot = {
        "run_id": state.get("run_id", now_iso),
        "data_time": state.get("data_time"),
        "current_aqi": state.get("current_aqi"),
        "predicted_aqi": state.get("predicted_aqi"),
        "forecasts": state.get("forecasts"),
        "retrain_triggered": retrain_triggered,
        "retrain_status": retrain_status,
    }
    _save_persistent_state(final_snapshot)

    return {
        "drift_events": drift_events,
        "retrain_triggered": retrain_triggered,
        "retrain_status": retrain_status,
    }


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

checkpointer = MemorySaver()
_compiled_app = graph.compile(checkpointer=checkpointer)


class _AgentRunner:
    def invoke(self, state: Dict[str, Any], config: Dict[str, Any] = None):
        cfg = config or {"configurable": {"thread_id": "agentweather-karachi-main"}}
        return _compiled_app.invoke(state, config=cfg)


app = _AgentRunner()

if __name__ == "__main__":
    print("Running Live 4-Agent LangGraph...\n")
    result = app.invoke({"language": "English"})
    print(f"Live Data Time: {result['data_time']}")
    print(f"Current AQI: {result['current_aqi']:.1f} | 24h Forecast AQI: {result['predicted_aqi']:.1f}")
    print(f"Forecasts ({len(result['forecasts'])} targets): {result['forecasts']}")