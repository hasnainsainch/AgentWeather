import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

def train_model():
    print("Features load ho rahe hain...")
    df = pd.read_csv("data/karachi_features.csv")

    # Input features (X) aur Target (y) alag karna
    features = [
        "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "pm2_5", "pm10", "us_aqi", "hour", "day_of_week",
        "aqi_lag_1", "aqi_lag_3", "aqi_lag_24"
    ]
    X = df[features]
    y = df["target_aqi_24h"]

    # Time-series ke liye chronological split (shuru ka 80% train, aakhir ka 20% test)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print("Random Forest model train ho raha hai...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Test data par prediction aur error (MAE) check karna
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    print(f"Model Training Complete! Test MAE: {mae:.2f} AQI points")

    # Model ko save karna
    joblib.dump(model, "models/aqi_model.pkl")
    print("Model 'models/aqi_model.pkl' mein save ho gaya!")

if __name__ == "__main__":
    train_model()