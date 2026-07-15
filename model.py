from pathlib import Path
import pandas as pd
import joblib

model_path = Path(__file__).parent /  "house_price_pipeline.pkl"
columns_path = Path(__file__).parent / "feature_names.pkl"

def load_artifacts():
    global model, feature_names
    model = joblib.load(model_path)
    feature_names = joblib.load(columns_path)

def predict_price(data: dict) -> float:
    df = pd.DataFrame([data])
    df = df[feature_names]
    predicted_price = model.predict(df)[0]
    return predicted_price

    