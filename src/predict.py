import pandas as pd
import joblib

def predict_next_24h():
    # Saved model aur latest features load karna
    model = joblib.load("models/aqi_model.pkl")
    df = pd.read_csv("data/karachi_features.csv")

    features = [
        "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "pm2_5", "pm10", "us_aqi", "hour", "day_of_week",
        "aqi_lag_1", "aqi_lag_3", "aqi_lag_24"
    ]

    # Sab se aakhri (latest) row lena
    latest_row = df[features].iloc[[-1]]
    current_aqi = latest_row["us_aqi"].values[0]

    # Agle 24 ghante ka AQI predict karna
    predicted_aqi = model.predict(latest_row)[0]

    print(f"\nCurrent Karachi AQI: {current_aqi:.1f}")
    print(f"Predicted AQI (24h later): {predicted_aqi:.1f}")

    # Explainability: Kaunse 3 features sab se zyada asar daal rahe hain
    importances = pd.Series(model.feature_importances_, index=features)
    top_3 = importances.sort_values(ascending=False).head(3)

    print("\nTop 3 Factors driving this prediction:")
    for feat, score in top_3.items():
        print(f" - {feat}: {score * 100:.1f}%")

if __name__ == "__main__":
    predict_next_24h()