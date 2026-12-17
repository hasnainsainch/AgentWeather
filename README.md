# AgentWeather — Karachi 24-Hour Weather & AQI Forecasting System

Live Dashboard: https://agentweather-ymzwaappntm8iexzosfrfth.streamlit.app/
GitHub Repository: https://github.com/hasnainsainch/AgentWeather

AgentWeather is an end-to-end machine learning and multi-agent pipeline that forecasts 6 weather and air-quality categories (8 target metrics total) for Karachi, Pakistan 24 hours ahead. It fetches live hourly observations from Open-Meteo, runs multi-model inference, and passes results through a 4-agent LangGraph workflow that evaluates safety thresholds, writes targeted health advisories in English and Urdu, generates a time-aware news-style weather bulletin, checks for data and model drift, and logs every run for auditing.

---

## 1. Project Architecture & Build Progression

1. **Data Collection & Feature Engineering (`src/features.py`):** Fused hourly weather and air-quality observations for Karachi across a 60-day window (1,440 hourly rows), engineered lag, 1-hour diff, and 6h/24h rolling features, and created 24-hour shifted targets while keeping the newest 24 hours strictly for forward forecasting.
2. **Feature Store Sync (`src/push_features.py`):** Synced historical features to Hopsworks Feature Store (`karachi_features`) and tracked sync metadata in `data/hopsworks_sync_status.json`.
3. **Multi-Target Training & Benchmarking (`src/train.py`):** Trained models across 8 separate 24-hour targets using 3 model families plus a 24-hour Naive Persistence baseline, saving the winning `.joblib` model per target along with `models/metrics.json` and `models/model_comparison.csv`.
4. **Live Ingestion & 4-Agent LangGraph Layer (`src/agent.py`):** Built a stateful 4-node graph (`Forecast -> Alert -> Weather Report -> Drift`) that fetches live 72-hour Karachi data from Open-Meteo (`Asia/Karachi`), runs live `.joblib` inference, uses PKT (UTC+5) time for dynamic greetings, calls Groq LLM with deterministic fallbacks, and writes full operational logs.
5. **Web Dashboard (`app.py`):** Deployed on Streamlit Community Cloud with 30-minute cached live Open-Meteo refreshes (`@st.cache_data(ttl=1800)`), live observation timestamps, 8-target predictions, rule-based alerts, bilingual advisories, feature drivers, model comparisons, operational logs, and a live 72-hour AQI chart.
6. **CI/CD Automation (`.github/workflows/pipeline.yml`):** Configured GitHub Actions for scheduled pipeline execution.

---

## 2. Data Sources, Feature Engineering & Imputation

### Data Sources & Targets
- **Location:** Karachi, Pakistan (`24.8607° N, 67.0011° E`, `Asia/Karachi` PKT).
- **APIs:** Open-Meteo Weather Forecast API and Open-Meteo Air Quality API, time-aligned on hourly timestamps.
- **Historical Training Dataset:** 1,440 hourly rows synced to Hopsworks Feature Store (`karachi_features`).
- **Live Inference Window:** Rolling 72-hour live window fetched directly from Open-Meteo (with local `data/karachi_features.csv` fallback if offline).
- **Forecasted Targets (24h ahead):**
  1. Air Quality (`target_aqi_24h`)
  2. Temperature in °C (`target_temp_24h`)
  3. Relative Humidity in % (`target_humidity_24h`)
  4. Precipitation in mm (`target_precip_24h`) and Rain Probability in % (`target_rain_prob_24h`)
  5. UV Index (`target_uv_24h`)
  6. Wind Speed in km/h (`target_wind_speed_24h`) and Wind Direction in degrees (`target_wind_dir_24h`)

### Engineered Features
- **Time features:** `hour`, `day`, `month`, `day_of_week`.
- **Lags & rate of change:** `lag_1`, `lag_3`, `lag_24`, and `diff_1h` across all 8 core metrics.
- **Rolling windows:** `roll_mean_6h` and `roll_mean_24h` across all 8 core metrics.

### Missing Value Imputation Strategy
- **Historical Backfill (`src/features.py`):** Sorted and deduplicated by timestamp, then imputed numeric gaps using time-based interpolation (`interpolate(method="time")`), followed by `ffill().bfill()`, and a column-median fallback (`0.0` if an entire column is missing). Rows with undefined 24h lags or future targets are dropped cleanly before training.
- **Live Inference (`src/agent.py`):** Incoming 72-hour API slices are forward/backward filled for minor sensor gaps, and any remaining `inf`, `-inf`, or `NaN` values in model feature vectors are replaced with `0.0` prior to `.predict()`.

---

## 3. Training, Validation & Model Performance

### Evaluation Setup
Models were evaluated using a chronological time-based train/validation split (no random shuffling) with **MAE**, **RMSE**, and **R²**, benchmarked against a **24h Naive Baseline** (value from 24 hours earlier).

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

**Model Selection Notes:**
- On a 1,440-row hourly dataset, regularized `Linear_Ridge` generalized better than deeper tree ensembles and the MLP, which overfit on the validation split.
- On Karachi AQI, `Linear_Ridge` reduced RMSE by roughly 20% over the Naive Baseline (`29.02` vs `36.21`). Lower R² on AQI compared to temperature reflects unmeasured local traffic, dust, and industrial emission spikes.

---

## 4. 4-Agent LangGraph Workflow

The agentic layer in `src/agent.py` uses LangGraph (`StateGraph`) with persistent state via `MemorySaver` and a JSON snapshot (`data/agent_state.json`):

1. **Forecast Agent:**
   - Fetches the live 72-hour Karachi feature table from Open-Meteo and runs inference across all saved `models/target_*.joblib` bundles.
   - Clamps physical bounds (`>= 0` for AQI, precipitation, rain probability, humidity, UV, and wind speed; `<= 100` for humidity and rain probability).
   - Extracts top AQI feature drivers via SHAP (with permutation-importance fallback in `app.py` for linear models).
   - Appends every forecast to `data/forecast_ledger.csv` (and optionally syncs to Hopsworks `agentweather_forecast_ledger` when `SYNC_HOPSWORKS_LIVE=true`).

2. **Alert Agent:**
   - Applies deterministic hazard rules across all 6 categories:
     - **AQI:** >= 200 HIGH, >= 150 HIGH, >= 100 MODERATE
     - **Temperature:** >= 40°C HIGH, >= 36°C MODERATE, <= 10°C MODERATE
     - **Humidity:** >= 85% HIGH, >= 75% MODERATE
     - **Precipitation / Rain Prob:** >= 25 mm or >= 85% HIGH; >= 5 mm or >= 60% MODERATE
     - **UV Index:** >= 8 HIGH, >= 6 MODERATE
     - **Wind Speed:** >= 45 km/h HIGH, >= 30 km/h MODERATE
   - Calls Groq (`openai/gpt-oss-20b`) to generate clear guidance for the **General Public**, **Sensitive Groups**, and **Outdoor Workers** in **English** or **Urdu**.

3. **Weather Report Agent:**
   - Computes the current Karachi PKT timestamp (`UTC+5`) and appropriate greeting (`Good morning` / `Good afternoon` / `Good evening`) and generates a concise, news-style 24-hour weather bulletin from the live forecasts and active alerts.

4. **Drift Agent:**
   - **Data Drift:** Compares the live 24-hour Open-Meteo window against the historical training distribution (`data/karachi_features.csv`) using both **Z-score** (`> 2.0`) and **two-sample KS-test** (`p < 0.01` and `ks_stat > 0.35`) across `us_aqi`, `temperature_2m`, and `relative_humidity_2m`.
   - **Model Drift:** Compares the prior `target_aqi_24h` forecast in `data/forecast_ledger.csv` against the current observed AQI against a `2.5x` validation MAE threshold (`models/metrics.json`).
   - Logs all checks to `data/drift_log.csv` and flags `retrain_triggered` (auto-spawns `src/train.py` in a non-blocking subprocess when `AUTO_RETRAIN=true`).

---

## 5. Agent Performance, Drift & Failure Handling

- **Alert Quality:** Hazard detection is strictly rule-based prior to LLM invocation, preventing missed warnings or hallucinated severity levels while letting the LLM tailor clear audience-specific advice.
- **Full Audit Logging:** Every LLM call records timestamp (PKT), agent name, status (`success`, `fallback_no_key`, or `failed`), latency in ms, full prompt, full response, and error message in `data/agent_call_log.csv`.
- **Fallback Verification:** Before `GROQ_API_KEY` was added to Streamlit Cloud Secrets, `fallback_no_key` events triggered clean deterministic advisories and bulletins without breaking the UI. Once configured, live Groq calls succeeded consistently.
- **Drift Monitoring:** Live comparisons against the historical baseline actively log Z-score, KS-statistic, p-value, and model error metrics into `data/drift_log.csv`.

---

## 6. Issues Faced & Bug Fixes

- **Stale Static CSVs on Deployed Dashboard:** Initially, `app.py` and `src/agent.py` read static `data/karachi_features.csv` and `data/predictions_24h.csv`, freezing the UI on the deployment date. Fixed by adding `fetch_live_karachi_features()` (live Open-Meteo Weather + AQI APIs with 30-minute Streamlit caching) and running live `.joblib` inference directly.
- **Static "Good evening" Greeting:** Without local time context in the prompt, the LLM defaulted to "Good evening" regardless of hour. Fixed by injecting `Asia/Karachi` (PKT, UTC+5) timestamps and dynamic time-of-day greetings into `weather_report_agent`.
- **Hopsworks Rust HDFS Memory Crash:** Calling `fg.insert()` during live interactive runs triggered a Rust HDFS native memory allocation crash (`memory allocation of 352518912 bytes failed`) on Windows and risked OOM on Streamlit Cloud. Fixed by gating live Hopsworks ledger writes behind `SYNC_HOPSWORKS_LIVE=true` while keeping local CSV ledger logging active and Hopsworks batch sync in `src/push_features.py`.
- **Negative Rain & Precipitation Values:** Unconstrained `Linear_Ridge` predictions occasionally produced slightly negative values (e.g., `-0.37%` rain probability). Fixed by clamping physical bounds in `run_live_models()`.
- **SHAP `TreeExplainer` Incompatibility with Linear Models:** When `Linear_Ridge` outperformed tree models, `shap.TreeExplainer` failed. Added safe fallback handling plus permutation-importance Top Feature Drivers in `app.py`.
- **CSV Schema Mismatch ParserError:** Adding `ks_stat` and `ks_pvalue` to `drift_log.csv` broke pandas parsing against older 6-column rows. Fixed by resetting `drift_log.csv` and `agent_call_log.csv` with consistent headers.

---

## 7. Current Limitations

- **Single City:** Scoped to Karachi (`24.8607, 67.0011`).
- **Training Window:** Trained on 60 days (1,440 hourly rows); multi-season data (1–2 years) would allow tree and neural models to generalize better on AQI.
- **Resource Guards on Free Tier:** Auto-retraining (`AUTO_RETRAIN`) and live Hopsworks inserts (`SYNC_HOPSWORKS_LIVE`) are env-gated so interactive dashboard clicks stay within Streamlit Community Cloud's 1 GB RAM limit.

---

## 8. Running Locally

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

- `app.py` — Live Streamlit web dashboard
- `src/features.py` — Imputation and feature engineering pipeline
- `src/push_features.py` — Hopsworks Feature Store sync
- `src/train.py` — Multi-family training, Naive Baseline comparison, and model saving
- `src/predict.py` — 24-hour batch inference script
- `src/agent.py` — Live Open-Meteo fetcher + 4-Agent LangGraph workflow
- `models/` — Saved `.joblib` models, `metrics.json`, and `model_comparison.csv`
- `data/` — Historical features, `agent_state.json`, and operational CSV logs (`forecast_ledger.csv`, `agent_call_log.csv`, `drift_log.csv`)
- `.github/workflows/pipeline.yml` — Automated GitHub Actions CI/CD workflow