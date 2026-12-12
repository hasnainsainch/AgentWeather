import os
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# Karachi coordinates
LAT = 24.8607
LON = 67.0011

def fetch_openweather_live():
    """Optional live fusion from OpenWeather if API key is set."""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return None
    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?lat={LAT}&lon={LON}&appid={api_key}&units=metric"
        res = requests.get(url, timeout=10).json()
        return {
            "ow_temp": res["main"]["temp"],
            "ow_humidity": res["main"]["humidity"],
            "ow_wind_speed": res["wind"]["speed"] * 3.6,  # m/s to km/h
            "ow_wind_dir": res["wind"].get("deg", 0),
        }
    except Exception:
        return None

def fetch_aqicn_live():
    """Optional live AQI fusion from AQICN if API key is set."""
    token = os.getenv("AQICN_API_KEY")
    if not token:
        return None
    try:
        url = f"https://api.waqi.info/feed/geo:{LAT};{LON}/?token={token}"
        res = requests.get(url, timeout=10).json()
        if res.get("status") == "ok":
            return {"aqicn_aqi": float(res["data"]["aqi"])}
    except Exception:
        return None
    return None

def fetch_karachi_data():
    print("Karachi ka 60 din ka Weather data (all 6 metrics) fetch ho raha hai...")
    weather_url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={LAT}&longitude={LON}"
        f"&hourly=temperature_2m,relative_humidity_2m,precipitation,"
        f"precipitation_probability,uv_index,wind_speed_10m,wind_direction_10m"
        f"&past_days=60&forecast_days=2&timezone=Asia%2FKarachi"
    )
    weather_res = requests.get(weather_url, timeout=20).json()
    weather_df = pd.DataFrame(weather_res["hourly"])

    print("Karachi ka 60 din ka AQI data fetch ho raha hai...")
    aqi_url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality?"
        f"latitude={LAT}&longitude={LON}"
        f"&hourly=pm2_5,pm10,us_aqi"
        f"&past_days=60&forecast_days=2&timezone=Asia%2FKarachi"
    )
    aqi_res = requests.get(aqi_url, timeout=20).json()
    aqi_df = pd.DataFrame(aqi_res["hourly"])

    # Time-align aur merge
    df = pd.merge(weather_df, aqi_df, on="time", how="inner")

    # Live multi-source fusion (latest observed hour par average)
    ow_live = fetch_openweather_live()
    aqicn_live = fetch_aqicn_live()
    if ow_live:
        idx = df.index[-1]
        df.loc[idx, "temperature_2m"] = (df.loc[idx, "temperature_2m"] + ow_live["ow_temp"]) / 2
        df.loc[idx, "relative_humidity_2m"] = (df.loc[idx, "relative_humidity_2m"] + ow_live["ow_humidity"]) / 2
        print("OpenWeather live data fuse ho gaya.")
    if aqicn_live:
        idx = df.index[-1]
        df.loc[idx, "us_aqi"] = (df.loc[idx, "us_aqi"] + aqicn_live["aqicn_aqi"]) / 2
        print("AQICN live data fuse ho gaya.")

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/karachi_raw.csv", index=False)
    print(f"Done! Total {len(df)} rows aur {len(df.columns)} columns 'data/karachi_raw.csv' mein save ho gaye.")
    print("Columns:", list(df.columns))

if __name__ == "__main__":
    fetch_karachi_data()