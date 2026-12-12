from typing import TypedDict, Optional
import numpy as np
import pandas as pd
import joblib
import shap
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

# 1. Agent ki State (ab language aur SHAP drivers dono shamil hain)
class AgentState(TypedDict, total=False):
    language: str
    current_aqi: float
    predicted_aqi: float
    top_factors: str
    advisory: str

# 2. Node 1: ML Model + Live SHAP Drivers nikalna
def forecast_node(state: AgentState):
    model = joblib.load("models/aqi_model.pkl")
    df = pd.read_csv("data/karachi_features.csv")

    features = [
        "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "pm2_5", "pm10", "us_aqi", "hour", "day_of_week",
        "aqi_lag_1", "aqi_lag_3", "aqi_lag_24"
    ]

    latest_row = df[features].iloc[[-1]]
    current_aqi = float(latest_row["us_aqi"].values[0])
    predicted_aqi = float(model.predict(latest_row)[0])

    # Per-prediction SHAP values (sirf global importance nahi, is forecast ke exact drivers)
    explainer = shap.TreeExplainer(model)
    shap_vals = np.array(explainer.shap_values(latest_row)).flatten()

    shap_series = pd.Series(shap_vals, index=features)
    top_3 = shap_series.reindex(shap_series.abs().sort_values(ascending=False).index).head(3)

    formatted_factors = []
    for feat, impact in top_3.items():
        val = latest_row[feat].values[0]
        sign = "+" if impact >= 0 else ""
        formatted_factors.append(f"{feat}={val:.1f} ({sign}{impact:.1f} AQI impact)")

    top_factors = ", ".join(formatted_factors)

    return {
        "current_aqi": current_aqi,
        "predicted_aqi": predicted_aqi,
        "top_factors": top_factors
    }

# 3. Node 2: Groq LLM se SHAP-grounded Health Advisory (English / Urdu)
def advisory_node(state: AgentState):
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.3)
    language = state.get("language", "English")

    lang_instruction = (
        "Write the entire response in clear, natural Urdu script (اردو)."
        if language == "Urdu"
        else "Write the response in clear, concise English."
    )

    prompt = f"""
    You are AgentWeather, an air quality health advisor for Karachi, Pakistan.
    Current AQI: {state['current_aqi']:.1f}
    Predicted AQI (24 hours later): {state['predicted_aqi']:.1f}
    Top SHAP Drivers for this specific forecast: {state['top_factors']}

    Instructions:
    - {lang_instruction}
    - First, write 1 short sentence explaining WHY the AQI is predicted at this level using the exact SHAP drivers above.
    - Then give 3 practical bullet points for Karachi residents (outdoor activity, masks, and sensitive groups).
    """

    response = llm.invoke(prompt)
    return {"advisory": response.content}

# 4. LangGraph Workflow jodna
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