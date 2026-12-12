import os
import json
from datetime import datetime, timezone
import pandas as pd
import hopsworks
from dotenv import load_dotenv

load_dotenv()

FEATURES_PATH = "data/karachi_features.csv"
INFERENCE_PATH = "data/karachi_inference_24h.csv"
STATUS_PATH = "data/hopsworks_sync_status.json"


def _prepare_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    dt = pd.to_datetime(df["time"], utc=True).dt.tz_convert(None).dt.as_unit("us")
    df["time"] = dt
    df["timestamp"] = (dt.astype("int64") // 10**6).astype("int64")
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    for col in df.columns:
        if col not in ("time", "timestamp") and df[col].dtype == object:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _try_insert(fg, df: pd.DataFrame, label: str) -> bool:
    try:
        fg.insert(df, online=True, write_options={"wait_for_job": False})
        print(f"{label}: Hopsworks insert call complete ({len(df)} rows).")
        return True
    except Exception as exc:
        print(f"{label}: Hopsworks HDFS RPC write error ({type(exc).__name__}). Local fallback active.")
        return False


def push_to_hopsworks() -> None:
    if not os.path.exists(FEATURES_PATH):
        raise FileNotFoundError(f"'{FEATURES_PATH}' nahi mili. Pehle src/features.py run karein.")

    df = _prepare_df(FEATURES_PATH)
    inf_df = _prepare_df(INFERENCE_PATH) if os.path.exists(INFERENCE_PATH) else None

    api_key = os.getenv("HOPSWORKS_API_KEY")
    fg_synced = False
    inf_synced = False
    project_url = "https://eu-west.cloud.hopsworks.ai:443/p/60540"

    if api_key:
        print("Hopsworks se connect ho raha hai...")
        project = hopsworks.login(api_key_value=api_key)
        project_url = getattr(project, "get_url", lambda: project_url)()
        fs = project.get_feature_store()

        aqi_fg = fs.get_or_create_feature_group(
            name="karachi_aqi_features",
            version=3,
            primary_key=["timestamp"],
            event_time="time",
            description="Karachi 6-metric hourly weather and AQI features for 24h forecasting",
            online_enabled=True,
        )
        fg_synced = _try_insert(aqi_fg, df, "karachi_aqi_features (v3)")

        if inf_df is not None:
            inf_fg = fs.get_or_create_feature_group(
                name="karachi_inference_24h",
                version=2,
                primary_key=["timestamp"],
                event_time="time",
                description="Newest 24h Karachi feature rows for live 24h forecasting",
                online_enabled=True,
            )
            inf_synced = _try_insert(inf_fg, inf_df, "karachi_inference_24h (v2)")
    else:
        print("HOPSWORKS_API_KEY .env mein nahi mili; local feature store mode use ho raha hai.")

    status = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_url": project_url,
        "feature_group": {"name": "karachi_aqi_features", "version": 3, "rows": len(df), "synced": fg_synced},
        "inference_group": {
            "name": "karachi_inference_24h",
            "version": 2,
            "rows": len(inf_df) if inf_df is not None else 0,
            "synced": inf_synced,
        },
        "local_features_path": FEATURES_PATH,
        "local_inference_path": INFERENCE_PATH,
    }
    os.makedirs("data", exist_ok=True)
    with open(STATUS_PATH, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)

    print(f"Done! Status saved to '{STATUS_PATH}'.")


if __name__ == "__main__":
    push_to_hopsworks()