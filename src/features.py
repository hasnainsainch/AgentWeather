import pandas as pd

def create_features():
    print("Raw data load ho raha hai...")
    df = pd.read_csv("data/karachi_raw.csv")

    # 'time' ko proper datetime format mein convert karna
    df["time"] = pd.to_datetime(df["time"])

    # Time-based features (kis waqt aur kis din ka data hai)
    df["hour"] = df["time"].dt.hour
    df["day_of_week"] = df["time"].dt.dayofweek

    # Lag features (1 ghanta, 3 ghante, aur 24 ghante pehle AQI kya tha)
    df["aqi_lag_1"] = df["us_aqi"].shift(1)
    df["aqi_lag_3"] = df["us_aqi"].shift(3)
    df["aqi_lag_24"] = df["us_aqi"].shift(24)

    # Target: Agle 24 ghante baad ka AQI (jo model predict karega)
    df["target_aqi_24h"] = df["us_aqi"].shift(-24)

    # Khali (NaN) rows hatana jo shift() ki wajah se bani hain
    df = df.dropna().reset_index(drop=True)

    # Clean features CSV mein save karna
    df.to_csv("data/karachi_features.csv", index=False)
    print(f"Done! {len(df)} clean rows 'data/karachi_features.csv' mein save ho gayin.")
    print(df[["time", "us_aqi", "aqi_lag_1", "aqi_lag_24", "target_aqi_24h"]].tail())

if __name__ == "__main__":
    create_features()