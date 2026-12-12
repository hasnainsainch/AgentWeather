import requests
import pandas as pd

# Karachi coordinates
LAT = 24.8607
LON = 67.0011

def fetch_karachi_data():
    print("Karachi ka 60 din ka Weather data fetch ho raha hai...")
    weather_url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={LAT}&longitude={LON}"
        f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m"
        f"&past_days=60&forecast_days=2&timezone=Asia%2FKarachi"
    )
    weather_res = requests.get(weather_url).json()
    weather_df = pd.DataFrame(weather_res["hourly"])

    print("Karachi ka 60 din ka AQI data fetch ho raha hai...")
    aqi_url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality?"
        f"latitude={LAT}&longitude={LON}"
        f"&hourly=pm2_5,pm10,us_aqi"
        f"&past_days=60&forecast_days=2&timezone=Asia%2FKarachi"
    )
    aqi_res = requests.get(aqi_url).json()
    aqi_df = pd.DataFrame(aqi_res["hourly"])

    # Dono tables ko 'time' column par merge karna
    df = pd.merge(weather_df, aqi_df, on="time", how="inner")

    # CSV file mein save karna
    df.to_csv("data/karachi_raw.csv", index=False)
    print(f"Done! Total {len(df)} ghanton ka data 'data/karachi_raw.csv' mein save ho gaya.")

if __name__ == "__main__":
    fetch_karachi_data()