import os
from typing import TypedDict
import numpy as np
import pandas as pd
import joblib
import shap
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

load_dotenv()


class AgentState(TypedDict, total=False):
    language: str
    current_aqi: float
    predicted_aqi: float
    top_factors: str
    advisory: str


def forecast_node(state: AgentState):
    bundle_path = "models/target_aqi_24h.joblib"
    if not os.path.exists(bundle_path):
        raise FileNotFoundError(f"'{bundle_path}' nahi mili. Pehle src/train.py run karein.")

    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

    df = pd.read_csv("data/karachi_features.csv")
    if "time" in df.columns:
        df = df.sort_values("time").reset_index(drop=True)

    valid_cols = [c for c in feature_cols if c in df.columns]
    latest_row = df[valid_cols].iloc[[-1]].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    current_aqi = float(df["us_aqi"].iloc[-1]) if "us_aqi" in df.columns else 0.0

    preds_path = "data/predictions_24h.csv"
    if os.path.exists(preds_path):
        preds_df = pd.read_csv(preds_path)
        if "pred_target_aqi_24h" in preds_df.columns and len(preds_df) > 0:
            predicted_aqi = float(preds_df["pred_target_aqi_24h"].iloc[-1])
        else:
            predicted_aqi = float(model.predict(latest_row)[0])
    else:
        predicted_aqi = float(model.predict(latest_row)[0])

    # Per-prediction SHAP values
    try:
        explainer = shap.TreeExplainer(model)
        shap_vals = np.array(explainer.shap_values(latest_row)).flatten()
        shap_series = pd.Series(shap_vals, index=valid_cols)
        top_3 = shap_series.reindex(shap_series.abs().sort_values(ascending=False).index).head(3)

        formatted_factors = []
        for feat, impact in top_3.items():
            val = float(latest_row[feat].iloc[0])
            sign = "+" if impact >= 0 else ""
            formatted_factors.append(f"{feat}={val:.1f} ({sign}{impact:.1f} AQI impact)")
        top_factors = ", ".join(formatted_factors)
    except Exception:
        top_factors = state.get("top_factors", "us_aqi, wind_speed_10m_roll_mean_24h, pm2_5")

    return {
        "current_aqi": current_aqi,
        "predicted_aqi": predicted_aqi,
        "top_factors": top_factors,
    }


def advisory_node(state: AgentState):
    language = state.get("language", "English")
    current_aqi = state["current_aqi"]
    predicted_aqi = state["predicted_aqi"]
    top_factors = state["top_factors"]

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        if language == "Urdu":
            return {
                "advisory": (
                    f"کراچی کا موجودہ ایئر کوالٹی انڈیکس (AQI) {current_aqi:.1f} ہے اور اگلے 24 گھنٹوں میں "
                    f"{predicted_aqi:.1f} متوقع ہے۔\n"
                    "- باہر غیر ضروری جسمانی سرگرمیاں محدود رکھیں۔\n"
                    "- گرد و غبار سے بچاؤ کے لیے ماسک کا استعمال کریں۔\n"
                    "- بچے، بزرگ اور سانس کے مریض خصوصی احتیاط کریں۔"
                )
            }
        return {
            "advisory": (
                f"Current Karachi AQI is {current_aqi:.1f} and is forecasted to reach {predicted_aqi:.1f} in 24 hours "
                f"driven by {top_factors}.\n"
                "- Limit strenuous outdoor activity during peak pollution hours.\n"
                "- Wear a protective mask when commuting in high-traffic areas.\n"
                "- Sensitive groups (children, elderly, asthma patients) should stay indoors if air feels hazy."
            )
        }

    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.3, api_key=api_key)

    lang_instruction = (
        "Write the entire response ONLY in clear, natural Urdu script (اردو). Do not leave English variable names untranslated; explain them naturally in Urdu."
        if language == "Urdu"
        else "Write the response in clear, concise English."
    )

    prompt = f"""
You are AgentWeather, an air quality health advisor for Karachi, Pakistan.
Current AQI: {current_aqi:.1f}
Predicted AQI (24 hours later): {predicted_aqi:.1f}
Top SHAP Drivers for this specific forecast: {top_factors}

Instructions:
- {lang_instruction}
- First, write 1 short sentence explaining WHY the AQI is predicted at this level using the drivers above.
- Then give 3 practical bullet points for Karachi residents (outdoor activity, masks, and sensitive groups).
"""

    response = llm.invoke(prompt)
    return {"advisory": response.content}


graph = StateGraph(AgentState)
graph.add_node("forecast", forecast_node)
graph.add_node("generate_advisory", advisory_node)

graph.add_edge(START, "forecast")
graph.add_edge("forecast", "generate_advisory")
graph.add_edge("generate_advisory", END)

app = graph.compile()

if __name__ == "__main__":
    print("AgentWeather chal raha hai...\n")
    result = app.invoke({"language": "English"})
    print(f"Current Karachi AQI: {result['current_aqi']:.1f}")
    print(f"Predicted AQI (24h): {result['predicted_aqi']:.1f}")
    print(f"Top SHAP Drivers: {result['top_factors']}\n")
    print("--- AI Health Advisory ---")
    print(result["advisory"])