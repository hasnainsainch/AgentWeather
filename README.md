# AgentWeather — Karachi 24-Hour Weather & AQI Forecasting System

Live App: https://agentweather-ymzwaappntm8iexzosfrfth.streamlit.app/
Repository: https://github.com/hasnainsainch/AgentWeather

AgentWeather is an end-to-end machine learning and multi-agent pipeline built to forecast 8 weather and air quality metrics for Karachi, Pakistan 24 hours ahead. Instead of stopping at raw model predictions, the system runs a 4-agent LangGraph workflow that checks safety thresholds, generates health advisories in English and Urdu, drafts a short weather bulletin, and monitors for data and model drift.

---

## 1. Project Lifecycle (How It Was Built)

I built this project incrementally and pushed changes stage by stage rather than dumping everything in one commit:

1. **Data Collection & Feature Engineering (`src/features.py`):** Started by pulling hourly weather and air quality data for Karachi and engineering time-series features (lags and rolling windows) to create a clean 1,440-row dataset (60 days of hourly observations).
2. **Feature Store Integration (`src/push_features.py`):** Connected the feature pipeline to Hopsworks Feature Store so engineered features are versioned and synced automatically, with local status tracking in `data/hopsworks_sync_status.json`.
3. **Multi-Target Training & Model Selection (`src/train.py`):** Built a training pipeline for 8 separate 24-hour targets. Added 3 distinct model families plus a 24-hour Naive Persistence baseline to make sure ML models actually beat a simple "tomorrow equals today" benchmark.
4. **Inference Pipeline (`src/predict.py`):** Created a standalone prediction script that loads the best saved `.joblib` model per target and outputs `data/predictions_24h.csv`.
5. **4-Agent LangGraph System (`src/agent.py`):** Built a stateful 4-node graph (Forecast -> Alert -> Weather Report -> Drift) with Groq LLM integration, deterministic fallbacks, and CSV operational logging.
6. **Dashboard & UI Polish (`app.py`):** Built the Streamlit frontend to display live forecasts, alerts, SHAP/permutation feature drivers, model comparison tables, operational logs, and a 72-hour AQI trend chart.
7. **CI/CD & Cloud Deployment (`.github/workflows/pipeline.yml`):** Automated the pipeline using GitHub Actions and deployed the dashboard to Streamlit Community Cloud.

---

## 2. Data Pipeline & Feature Engineering

- **Source:** Hourly meteorological and air quality data for Karachi (US AQI, PM2.5, temperature, relative humidity, precipitation, rain probability, UV index, wind speed, and wind direction).
- **Dataset Size:** 1,440 hourly rows synced to Hopsworks Feature Store.
- **Engineered Features:**
  - Lag features (e.g., `us_aqi_lag_3`, `us_aqi_lag_24`, `temperature_2m_lag_24`, `relative_humidity_2m_lag_24`)
  - Rolling statistics (e.g., `us_aqi_roll_mean_6h`, `wind_speed_10m_roll_mean_24h`)
  - 8 shifted 24-hour target columns (`target_aqi_24h`, `target_temp_24h`, `target_humidity_24h`, `target_precip_24h`, `target_rain_prob_24h`, `target_uv_24h`, `target_wind_speed_24h`, `target_wind_dir_24h`).

---

## 3. Training, Testing & Model Performance

### Evaluation Setup
Because this is time-series data, I avoided random shuffling to prevent data leakage. Models were trained on historical windows and evaluated on held-out future timestamps using MAE, RMSE, and R². Every model was benchmarked against a **24h Naive Baseline**.

### Model Families Tested
- **Baseline:** `Naive_Baseline_24h`
- **Linear:** `Linear_Ridge`
- **Classical Tree-Based:** `Classical_HistGB` (HistGradientBoosting), `Classical_RandomForest`
- **Neural Network:** `DeepLearning_MLP`

### Key Results (from `models/model_comparison.csv`)

**Target: `target_aqi_24h`**
| Model | Family | MAE | RMSE | R² | Selected |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Naive_Baseline_24h | Baseline | 28.0000 | 36.2125 | -0.2086 | No |
| **Linear_Ridge** | **Linear** | **22.1041** | **29.0198** | **0.2239** | **Yes** |
| Classical_HistGB | Classical | 23.0825 | 30.6281 | 0.1354 | No |
| Classical_RandomForest | Classical | 23.3836 | 31.2902 | 0.0977 | No |
| DeepLearning_MLP | DeepLearning | 26.6539 | 36.0560 | -0.1981 | No |

**Target: `target_temp_24h`**
| Model | Family | MAE | RMSE | R² | Selected |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Naive_Baseline_24h | Baseline | 1.3097 | 1.6671 | 0.7029 | No |
| **Linear_Ridge** | **Linear** | **1.3282** | **1.6538** | **0.7076** | **Yes** |
| Classical_HistGB | Classical | 1.3692 | 1.7759 | 0.6629 | No |
| Classical_RandomForest | Classical | 1.4413 | 1.8551 | 0.6321 | No |
| DeepLearning_MLP | DeepLearning | 4.7690 | 5.8595 | -2.6701 | No |

**Honest Observations on Accuracy:**
- `Linear_Ridge` consistently outperformed both tree ensembles and the MLP on this 1,440-row dataset. With a relatively small hourly window, Ridge regularizes well and avoids overfitting, whereas `DeepLearning_MLP` overfit heavily (negative R²).
- AQI R² (0.2239) is much lower than temperature R² (0.7076), which is expected: urban air quality in Karachi is affected by sudden unmeasured events (traffic congestion, industrial emissions, dust) that weather sensors alone cannot fully capture. Even so, Ridge cut AQI RMSE by ~20% compared to the Naive Baseline (29.02 vs 36.21).

---

## 4. How the 4-Agent LangGraph Workflow Works

The agentic layer is built in `src/agent.py` using LangGraph (`StateGraph`). When triggered from the dashboard or CLI, state flows sequentially through four agents:

1. **Forecast Agent:**
   - Loads the latest 24-hour predictions for all 8 targets and clamps physically impossible values (e.g., AQI, rain, UV, humidity, wind speed cannot be negative).
   - Computes feature drivers (SHAP `TreeExplainer` for tree models, falling back to permutation importance for linear models).
   - Appends every run to `data/forecast_ledger.csv`.

2. **Alert Agent:**
   - Evaluates predictions against fixed, deterministic safety rules (e.g., AQI >= 150 HIGH, Temp >= 40°C HIGH, UV >= 8 HIGH, Wind >= 30 km/h MODERATE).
   - Sends the drivers and active alerts to Groq (`openai/gpt-oss-20b`) to generate tailored health advice for the General Public, Sensitive Groups, and Outdoor Workers in either **English** or **Urdu**.
   - If the API key is missing or the LLM call fails, it switches cleanly to a rule-based fallback template so the app never crashes. Every call (status, latency, prompt/response preview) is logged in `data/agent_call_log.csv`.

3. **Weather Report Agent:**
   - Takes the structured 8-target forecast and active alerts and writes a concise, TV-anchor style 24-hour Karachi weather bulletin in the selected language.

4. **Drift Agent:**
   - **Data Drift:** Compares the last 24-hour mean against the historical mean for `us_aqi`, `temperature_2m`, and `relative_humidity_2m` using a Z-score threshold (> 2.0).
   - **Model Drift:** Compares the latest forecast shift against 2.5x the validation MAE stored in `models/metrics.json`.
   - Logs all checks to `data/drift_log.csv` and raises a `retrain_triggered` flag in the UI when thresholds are crossed.

---

## 5. Issues Faced & Bug Fixes (Real Deployment Log)

A few real bugs came up during local testing and Streamlit Cloud deployment that had to be fixed:

- **Negative Rain & Precipitation Predictions:** Because `Linear_Ridge` is an unconstrained linear model, dry weather caused it to output `-0.37%` rain probability and `-0.0036` mm precipitation (which showed up as `-0%` in the weather bulletin). Fixed by clamping all non-negative physical metrics with `max(0.0, val)` in both `app.py` and `src/agent.py`.
- **SHAP `TreeExplainer` Crash on Linear Models:** Once `Linear_Ridge` beat `RandomForest` during automated model selection, `shap.TreeExplainer` threw an exception because Ridge is not a tree model. Fixed by wrapping SHAP in a safe fallback and adding `permutation_importance` so Top Feature Drivers always render reliably.
- **Unformatted Raw Floats in Dashboard:** The 8-target table initially displayed 15-digit raw floats (e.g., `77.74048124258672`). Fixed by rounding numeric columns to 2 decimal places before rendering.
- **Missing `GROQ_API_KEY` on Streamlit Cloud:** Local runs worked via `.env`, but Streamlit Cloud initially fell back to static advisories because `.env` is not pushed to GitHub. Fixed by configuring `GROQ_API_KEY` in Streamlit Cloud Secrets and verifying live LLM calls in `agent_call_log.csv`.
- **Windows `venv` PATH Conflict:** Running `git` inside an active Windows virtual environment occasionally failed to recognize system commands. Resolved by running Git operations from a clean terminal session outside `venv`.

---

## 6. What Is Included vs. Current Limitations

**Included:**
- Automated 8-target forecasting across 3 ML families + baseline
- Hopsworks Feature Store sync and GitHub Actions CI/CD
- 4-Agent LangGraph pipeline with English/Urdu support and fallback handling
- Live Drift Detection and 3 operational audit logs (`forecast_ledger.csv`, `agent_call_log.csv`, `drift_log.csv`)

**Current Limitations:**
- **Single-City Scope:** Currently scoped to Karachi only.
- **Data History:** Trained on 60 days (1,440 hourly rows); adding 1–2 years of seasonal data would improve AQI generalization and make tree/neural models more competitive.
- **Retraining Trigger:** The Drift Agent flags and logs `trigger_retrain`, while actual retraining runs on the scheduled/manual GitHub Actions workflow rather than an autonomous webhook.

---

## 7. Running Locally

```bash
git clone [https://github.com/hasnainsainch/AgentWeather.git](https://github.com/hasnainsainch/AgentWeather.git)
cd AgentWeather
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the root directory:
```env
GROQ_API_KEY=your_groq_api_key_here
```

Run the dashboard:
```bash
python -m streamlit run app.py
```

---

## 8. Repository Structure

- `app.py` — Streamlit web dashboard
- `src/features.py` — Data fetching and feature engineering
- `src/push_features.py` — Hopsworks Feature Store sync
- `src/train.py` — Multi-family model training, baseline comparison, and model saving
- `src/predict.py` — 24-hour batch inference
- `src/agent.py` — 4-Agent LangGraph workflow (Forecast, Alert, Report, Drift)
- `models/` — Saved `.joblib` models, `metrics.json`, and `model_comparison.csv`
- `data/` — Features, predictions, and operational CSV logs
- `.github/workflows/pipeline.yml` — Automated GitHub Actions workflow