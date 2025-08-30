import joblib
import pandas as pd
import os

MODEL_PATH = os.path.join("models", "best_model.pkl")

def predict_premium(input_data: dict):
    """
    input_data: dict with keys matching training feature column names (excluding target).
    Returns predicted premium (float).
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Train model first.")

    model = joblib.load(MODEL_PATH)  # model is a pipeline(preprocessor + estimator)
    # Convert to DataFrame with single row
    df = pd.DataFrame([input_data])

    # Predict directly; pipeline will handle preprocessing
    pred = model.predict(df)
    return float(pred[0])