# AgentWeather — Karachi 24-Hour Weather & AQI Forecasting Agent
**Live Demo:** [AgentWeather — Karachi 24h Weather & AQI Dashboard](https://agentweather-ymzwaappntm8iexzosfrfth.streamlit.app/)

End-to-end machine learning, explainability, and agentic forecasting pipeline for **Karachi**, predicting 8 weather and air quality targets 24 hours ahead using historical hourly data, Hopsworks Feature Store integration, scikit-learn models, SHAP explainability, LangGraph + Groq advisory generation, GitHub Actions CI/CD, and a Streamlit dashboard.

## Pipeline Architecture

1. **Feature Engineering (`src/features.py`)**: Prepares hourly Karachi weather & air quality features (`data/karachi_features.csv`) and the latest 24-hour inference window (`data/karachi_inference_24h.csv`).
2. **Feature Store Sync (`src/push_features.py`)**: Connects to Hopsworks (`karachi_aqi_features` v3 and `karachi_inference_24h` v2) with resilient local sync status tracking (`data/hopsworks_sync_status.json`) when Windows HDFS RPC disconnects occur.
3. **Model Training (`src/train.py`)**: Trains 8 separate 24-hour forecasting models (`HistGradientBoostingRegressor` with `RandomForestRegressor` fallback) and saves model bundles + evaluation metrics (`models/metrics.json`).
4. **Batch & Live Inference (`src/predict.py`)**: Generates 24-hour forecasts for all 8 targets (`data/predictions_24h.csv`) along with top feature drivers.
5. **Explainable Advisory Agent (`src/agent.py`)**: Uses `shap.TreeExplainer` per-prediction impacts inside a LangGraph workflow to generate grounded English and Urdu health advisories.
6. **Interactive Dashboard (`app.py`)**: Streamlit interface displaying live vs. 24h predicted AQI, all 8 forecast metrics, English/Urdu AI health advisory, SHAP waterfall plot, and recent 72-hour AQI trends.
7. **CI/CD Automation (`.github/workflows/pipeline.yml`)**: Automated hourly and manual GitHub Actions workflow running feature engineering, Hopsworks sync, model training, and 24-hour inference.

## Forecast Targets (24h Horizon)
- `target_aqi_24h` (US AQI)
- `target_temp_24h` (Temperature °C)
- `target_humidity_24h` (Relative Humidity %)
- `target_precip_24h` (Precipitation)
- `target_rain_prob_24h` (Rain Probability %)
- `target_uv_24h` (UV Index)
- `target_wind_speed_24h` (Wind Speed)
- `target_wind_dir_24h` (Wind Direction °)

## Quickstart (Windows CMD)

```cmd
venv\Scripts\python src\features.py
venv\Scripts\python src\push_features.py
venv\Scripts\python src\train.py
venv\Scripts\python src\predict.py
venv\Scripts\python -m streamlit run app.py