import os
import pandas as pd
import hopsworks

def push_to_hopsworks():
    print("Karachi features load ho rahe hain...")
    df = pd.read_csv("data/karachi_features.csv")
    df["time"] = pd.to_datetime(df["time"])
    df["timestamp"] = (df["time"].astype("int64") // 10**9).astype("int64")

    print("Hopsworks se connect ho raha hai...")
    project = hopsworks.login(api_key_value=os.environ.get("HOPSWORKS_API_KEY"))
    fs = project.get_feature_store()

    print("Feature Group create/load ho raha hai...")
    aqi_fg = fs.get_or_create_feature_group(
        name="karachi_aqi_features",
        version=2,
        primary_key=["timestamp"],
        event_time="time",
        time_travel_format="HUDI",
        description="Karachi hourly weather and AQI features for 24h forecasting"
    )

    print("Data Hopsworks Feature Store mein upload ho raha hai...")
    aqi_fg.insert(df)
    print("Done! Karachi features Hopsworks Feature Store mein save ho gaye.")

if __name__ == "__main__":
    push_to_hopsworks()