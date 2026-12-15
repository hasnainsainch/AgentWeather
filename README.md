# AgentWeather — Karachi 24-Hour Weather & AQI Forecasting System

Live Dashboard: https://agentweather-ymzwaappntm8iexzosfrfth.streamlit.app/
GitHub Repository: https://github.com/hasnainsainch/AgentWeather

AgentWeather is an end-to-end machine learning and multi-agent pipeline that forecasts 6 weather and air-quality categories (8 target metrics total) for Karachi, Pakistan 24 hours ahead. Beyond raw ML predictions, it runs a 4-agent LangGraph workflow that evaluates safety thresholds, writes targeted health advisories in English and Urdu, generates a short news-style weather bulletin, checks for data and model drift, and logs every run for auditing.

---

## 1. Project Lifecycle (Build & Commit Progression)

I built and pushed this system in stages rather than a single dump:

1. **Data Collection & Feature Engineering (`src/features.py`):** Pulled hourly weather and air quality observations for Karachi and built lag and rolling features across a 60-day window (1,440 hourly rows).
2. **Feature Store Sync (`src/push_features.py`):** Connected the feature pipeline to Hopsworks Feature Store (`karachi_features`) and tracked sync metadata locally in `data/hopsworks_sync_status.json`.
3. **Multi-Target Training & Benchmarking (`src/train.py`):** Trained models across 8 separate 24-hour targets using 3 model families plus a 24-hour Naive Persistence baseline, saving the winning `.joblib` model per target along with `models/metrics.json` and `models/model_comparison.csv`.
4. **Batch Inference (`src/predict.py`):** Built a standalone inference script to generate 24-hour predictions into `data/predictions_24h.csv`.
5. **4-Agent LangGraph Layer (`src/agent.py`):** Built the stateful 4-node graph (Forecast -> Alert -> Weather Report -> Drift) with Groq LLM calls, deterministic fallbacks, and CSV operational logging.
6. **Dashboard & Cloud Deployment (`app.py`):** Built the Streamlit dashboard with metrics, 8-target table, alerts, advisories, feature drivers, model comparisons, logs, and a 72-hour AQI chart, deployed to Streamlit Community Cloud.
7. **CI/CD Automation (`.github/workflows/pipeline.yml`):** Added GitHub Actions to automate feature updates and scheduled pipeline runs.
8. **Production Upgrade & Bug Fixes:** Upgraded the Forecast Agent to run live inference directly across all trained `.joblib` models, added Hopsworks ledger syncing (`agentweather_forecast_ledger`), switched to full prompt/response logging, added KS-test data drift and ledger-vs-observed model drift, added persistent state (`MemorySaver` + `data/agent_state.json`), and reset operational CSV schemas after column upgrades.

---

## 2. Data Sources, Feature Engineering & Imputation

### Data Sources & Targets
- **Location:** Karachi, Pakistan.
- **Dataset Size:** 1,440 hourly rows (60 days of history) synced to Hopsworks Feature Store.
- **Metrics Forecasted (24h ahead):**
  1. Air Quality (`target_aqi_24h`)
  2. Temperature in °C (`target_temp_24h`)
  3. Relative Humidity in % (`target_humidity_24h`)
  4. Precipitation in mm (`target_precip_24h`) and Rain Probability in % (`target_rain_prob_24h`)
  5. UV Index (`target_uv_24h`)
  6. Wind Speed in km/h (`target_wind_speed_24h`) and Wind Direction in degrees (`target_wind_dir_24h`)

### Engineered Features
- Shifted 24-hour target columns built from historical backfill data, leaving the newest 24 hours strictly for forward forecasting.
- Lag features (e.g., `us_aqi_lag_3`, `us_aqi_lag_24`, `temperature_2m_lag_24`, `relative_humidity_2m_lag_24`).
- Rolling window features (e.g., `us_aqi_roll_mean_6h`, `wind_speed_10m_roll_mean_24h`).

### Missing Value Imputation Strategy
API gaps and rolling/lag window edges introduce missing values. To keep the pipeline clean without data leakage:
- **Forward-Fill (`ffill`):** Short sensor or API gaps in historical time-series rows are forward-filled so each timestamp only uses past observations.
- **Safe Inference Fallback:** During live inference in `src/agent.py`, any remaining `inf`, `-inf`, or `NaN` values in feature inputs are replaced with `0.0` before calling `.predict()` so partial API responses do not break the app.
- **No Backward-Fill Across Splits:** Backward-filling across the train/validation boundary was avoided to prevent future leakage.

---

## 3. Training, Validation & Model Performance

### Evaluation Setup
Because weather and AQI are sequential time series, random shuffling was avoided. Models were trained on earlier timestamps and evaluated on held-out future timestamps using **MAE**, **RMSE**, and **R²**. Every model was benchmarked against a **24h Naive Baseline** (assuming tomorrow's value equals today's value).

### Model Families Evaluated
- **Baseline:** `Naive_Baseline_24h`
- **Linear:** `Linear_Ridge`
- **Classical Tree-Based:** `Classical_HistGB` (HistGradientBoosting), `Classical_RandomForest`
- **Neural Network:** `DeepLearning_MLP`

### Validation Results (`models/model_comparison.csv`)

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

**Why `Linear_Ridge` Won:**
- On a 1,440-row hourly window, regularized linear models generalized better than deeper tree ensembles and the MLP, which overfit heavily (negative R² on both AQI and temperature).
- AQI R² (`0.2239`) is lower than temperature R² (`0.7076`), which is realistic for Karachi: sudden local traffic spikes, industrial emissions, and dust events are not fully visible in weather variables alone. Even so, Ridge cut AQI RMSE by roughly 20% compared to the Naive Baseline (`29.02` vs `36.21`).

---

## 4. 4-Agent LangGraph Workflow

The agentic layer lives in `src/agent.py` using LangGraph (`StateGraph`) with persistent state via `MemorySaver` and a JSON snapshot (`data/agent_state.json`). Every run flows sequentially through four agents:

1. **Forecast Agent:**
   - Loads every trained `models/target_*.joblib` model and runs live 24-hour inference on the latest engineered feature row (with `predictions_24h.csv` as a fallback).
   - Clamps physically impossible values (no negative AQI, rain, humidity, UV, or wind speed; humidity and rain probability capped at `100%`).
   - Extracts top AQI feature drivers via SHAP (with safe fallback when linear models are active).
   - Writes every forecast to `data/forecast_ledger.csv` and syncs it to Hopsworks Feature Store (`agentweather_forecast_ledger`).

2. **Alert Agent:**
   - Checks all 6 weather/AQI categories against fixed, validated hazard thresholds:
     - **AQI:** >= 200 HIGH, >= 150 HIGH, >= 100 MODERATE
     - **Temperature:** >= 40°C HIGH, >= 36°C MODERATE, <= 10°C MODERATE
     - **Humidity:** >= 85% HIGH, >= 75% MODERATE
     - **Precipitation / Rain Prob:** >= 25 mm or >= 85% HIGH; >= 5 mm or >= 60% MODERATE
     - **UV Index:** >= 8 HIGH, >= 6 MODERATE
     - **Wind Speed:** >= 45 km/h HIGH, >= 30 km/h MODERATE
   - Calls Groq (`openai/gpt-oss-20b`) to turn the active alerts and drivers into practical advice for the **General Public**, **Sensitive Groups**, and **Outdoor Workers** in either **English** or **Urdu**.

3. **Weather Report Agent:**
   - Takes the full 8-target forecast dictionary and active alerts and writes a concise, TV-anchor style 24-hour Karachi weather bulletin in the selected language.

4. **Drift Agent:**
   - **Data Drift:** Runs both **Z-score** (> 2.0) and **Kolmogorov-Smirnov (KS) two-sample test** (`p < 0.01` and `ks_stat > 0.35`) comparing the latest 24 hours against historical distributions for `us_aqi`, `temperature_2m`, and `relative_humidity_2m`.
   - **Model Drift:** Pulls the previous 24-hour AQI forecast from `data/forecast_ledger.csv` and compares it against the latest observed AQI against a `2.5x` validation MAE threshold (`models/metrics.json`).
   - Logs all checks to `data/drift_log.csv` and flags `retrain_triggered`. When `AUTO_RETRAIN=true`, it invokes `src/train.py` in a non-blocking subprocess so the dashboard never freezes.

---

## 5. Agent Performance, Drift & Failure Handling

- **Alert Quality:** Because hazard detection is strictly rule-based before the LLM runs, severe weather or smog thresholds cannot be missed or hallucinated by the model. The LLM is restricted to explaining causes and writing clear audience-specific guidance.
- **Full Audit Logging:** Every LLM call is logged with timestamp, agent name, status (`success`, `fallback_no_key`, or `failed`), latency in milliseconds, complete prompt, complete response, and error string in `data/agent_call_log.csv`.
- **Fallback Verification:** Before `GROQ_API_KEY` was added to Streamlit Cloud Secrets, the system logged `fallback_no_key` events and automatically served clean rule-based advisories and bulletins without crashing the UI. Once secrets were added, live Groq calls succeeded cleanly.
- **Drift Sensitivity:** On live runs, the Drift Agent actively flagged real distributional shifts (`retrain_triggered: True`) and logged both Z-score and KS-test statistics into `data/drift_log.csv`.

---

## 6. Issues Faced & Bug Fixes (Real Debugging Log)

- **Negative Rain & Precipitation Values:** Because `Linear_Ridge` is unconstrained, dry conditions occasionally produced `-0.37%` rain probability and `-0.0036 mm` precipitation (rendered as `-0%` in text). Fixed by clamping physical bounds (`max(0.0, val)` and `min(100.0, val)`) in both `src/agent.py` and `app.py`.
- **SHAP `TreeExplainer` Error on Linear Models:** When `Linear_Ridge` beat `RandomForest` during model selection, `shap.TreeExplainer` failed because Ridge is not tree-based. Wrapped SHAP extraction in a safe fallback so feature drivers always display without crashing.
- **CSV Schema Mismatch Crash on Streamlit Cloud:** After upgrading the Drift Agent to log `ks_stat` and `ks_pvalue` (8 columns), pandas threw a `ParserError` on `app.py` line 228 because the older `data/drift_log.csv` only had 6 header columns. Fixed by resetting `drift_log.csv` and `agent_call_log.csv`, regenerating clean headers via `src/agent.py`, and pushing the clean logs.
- **Raw Unformatted Floats in UI:** Predictions initially rendered with 15 decimal places (e.g., `77.74048124258672`). Fixed by rounding displayed values to 2 decimal places.
- **Missing Secrets on Cloud Deployment:** Local runs read `.env`, while Streamlit Cloud fell back to static templates until `GROQ_API_KEY` was configured in Streamlit Cloud Secrets.
- **Hopsworks Windows Warnings:** Local Windows runs printed Kerberos/HDFS proxy warnings when inserting into `agentweather_forecast_ledger`, though the Feature Group creation and insert succeeded cleanly.

---

## 7. Current Limitations

- **Single City:** Scoped to Karachi only.
- **History Length:** Trained on 60 days (1,440 hourly rows); 1–2 years of multi-season data would help tree and neural models outperform Ridge on AQI.
- **Auto-Retraining Guard:** Automatic subprocess retraining is gated behind `AUTO_RETRAIN=true` to avoid hitting Streamlit Community Cloud's 1 GB RAM limit during live user clicks; scheduled retraining runs via GitHub Actions.

---

## 8. Running Locally

```bash
git clone [https://github.com/hasnainsainch/AgentWeather.git](https://github.com/hasnainsainch/AgentWeather.git)
cd AgentWeather
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the root folder:
```env
GROQ_API_KEY=your_groq_api_key_here
HOPSWORKS_API_KEY=your_hopsworks_api_key_here
```

Run the 4-agent pipeline directly:
```bash
python src/agent.py
```

Launch the Streamlit dashboard:
```bash
python -m streamlit run app.py
```

---

## 9. Repository Structure

- `app.py` — Streamlit web dashboard
- `src/features.py` — Data ingestion, imputation, and feature engineering
- `src/push_features.py` — Hopsworks Feature Store sync
- `src/train.py` — Multi-family training, Naive Baseline comparison, and model saving
- `src/predict.py` — 24-hour batch inference
- `src/agent.py` — Upgraded 4-Agent LangGraph workflow (Forecast, Alert, Report, Drift)
- `models/` — Saved `.joblib` models, `metrics.json`, and `model_comparison.csv`
- `data/` — Features, predictions, `agent_state.json`, and operational CSV logs (`forecast_ledger.csv`, `agent_call_log.csv`, `drift_log.csv`)
- `.github/workflows/pipeline.yml` — Automated GitHub Actions CI/CD workflow