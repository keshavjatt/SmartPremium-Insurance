import pandas as pd
import joblib
import os

MODEL_PATH = os.path.join("models", "best_model.pkl")
TEST_CSV = os.path.join("data", "test.csv")
OUTPUT = os.path.join("data", "my_submission.csv")

def generate_submission():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Train model first.")
    if not os.path.exists(TEST_CSV):
        raise FileNotFoundError("Test CSV not found at data/test.csv")

    model = joblib.load(MODEL_PATH)
    test_df = pd.read_csv(TEST_CSV)

    # Drop unwanted columns if present (same as training)
    drop_cols = ["id", "Policy Start Date", "Customer Feedback"]
    X_test = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns], errors="ignore")

    preds = model.predict(X_test)
    submission = pd.DataFrame({
        "id": test_df["id"] if "id" in test_df.columns else range(len(preds)),
        "Premium Amount": preds
    })
    submission.to_csv(OUTPUT, index=False)
    print(f"Submission saved -> {OUTPUT}")

if __name__ == "__main__":
    generate_submission()