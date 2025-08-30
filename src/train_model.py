import os
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV
import mlflow
import mlflow.sklearn
import warnings
warnings.filterwarnings('ignore')

# If running from project root, ensure imports work:
from data_preprocessing import load_and_preprocess_data

def evaluate_and_print(name, y_test, y_pred):
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"{name} -> RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")
    return rmse, mae, r2

def train_and_evaluate(
    train_csv_path="data/train.csv",
    results_dir="models",
    experiment_name="SmartPremium_Experiment",
    random_state=42
):
    os.makedirs(results_dir, exist_ok=True)

    # Load data + preprocessor
    print("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, preprocessor = load_and_preprocess_data(train_csv_path)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")

    # Define models and param distributions for RandomizedSearchCV
    models_and_params = {
        "LinearRegression": {
            "estimator": Pipeline([("preprocessor", preprocessor),
                                   ("model", LinearRegression())]),
            "param_distributions": {}
        },
        "RandomForest": {
            "estimator": Pipeline([("preprocessor", preprocessor),
                                   ("model", RandomForestRegressor(
                                       random_state=random_state, 
                                       n_jobs=-1,  # Use all cores
                                       verbose=0))]),
            "param_distributions": {
                "model__n_estimators": [100, 150],  # Reduced options
                "model__max_depth": [None, 10, 15],  # Reduced options
                "model__min_samples_split": [2, 5]
            },
            "n_iter": 4  # Fewer iterations for RandomForest
        },
        "XGBoost": {
            "estimator": Pipeline([("preprocessor", preprocessor),
                                   ("model", XGBRegressor(
                                       objective="reg:squarederror", 
                                       random_state=random_state, 
                                       verbosity=0,
                                       n_jobs=-1))]),
            "param_distributions": {
                "model__n_estimators": [100, 150],
                "model__max_depth": [3, 6],
                "model__learning_rate": [0.05, 0.1],
                "model__subsample": [0.8, 1.0]
            },
            "n_iter": 4  # Fewer iterations for XGBoost
        }
    }

    # Setup MLflow experiment
    mlflow.set_experiment(experiment_name)

    best_model = None
    best_rmse = float("inf")
    best_name = None

    for name, cfg in models_and_params.items():
        print(f"\n--- Training: {name} ---")
        estimator = cfg["estimator"]
        params = cfg.get("param_distributions", {})
        n_iter = cfg.get("n_iter", 8)  # Default to 8 if not specified

        # If params empty -> simple fit, else RandomizedSearchCV
        if params:
            search = RandomizedSearchCV(
                estimator,
                param_distributions=params,
                n_iter=n_iter,  # Use dynamic n_iter
                scoring="neg_root_mean_squared_error",
                cv=2,  # Reduced from 3 to 2 folds
                random_state=random_state,
                n_jobs=-1,
                verbose=1
            )
            search.fit(X_train, y_train)
            best_estimator = search.best_estimator_
            best_params = search.best_params_
            print(f"Best params for {name}: {best_params}")
        else:
            estimator.fit(X_train, y_train)
            best_estimator = estimator
            best_params = {}

        # Predictions
        y_pred = best_estimator.predict(X_test)

        # Metrics
        rmse, mae, r2 = evaluate_and_print(name, y_test, y_pred)

        # MLflow logging
        with mlflow.start_run(run_name=f"{name}_run"):
            mlflow.log_param("model_name", name)
            # log best params if available
            for k, v in best_params.items():
                mlflow.log_param(k, v)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("r2", r2)

            # log model artifact with proper signature
            try:
                # Create input example for signature
                input_example = X_train.iloc[:1].copy()
                signature = mlflow.models.infer_signature(input_example, best_estimator.predict(input_example))
                
                mlflow.sklearn.log_model(
                    best_estimator, 
                    artifact_path="model",
                    signature=signature,
                    input_example=input_example
                )
            except Exception as e:
                print(f"Warning: Could not create signature - {e}")
                mlflow.sklearn.log_model(best_estimator, artifact_path="model")

        # Keep best model by RMSE
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = best_estimator
            best_name = name

    # Save best model locally
    out_path = os.path.join(results_dir, "best_model.pkl")
    joblib.dump(best_model, out_path, compress=3)  # Compress to save space
    print(f"\n✅ Best model: {best_name} with RMSE={best_rmse:.4f}")
    print(f"Saved best model to: {out_path}")
    
    return best_model, best_rmse

if __name__ == "__main__":
    train_and_evaluate()