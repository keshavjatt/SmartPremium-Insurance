import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def load_and_preprocess_data(filepath, test_size=0.2, random_state=42):
    """
    Load CSV, split X/y, build preprocessing pipeline (numeric + categorical),
    return X_train, X_test, y_train, y_test, preprocessor.
    """
    df = pd.read_csv(filepath)

    # Drop columns not used for modeling (if present)
    drop_cols = ["id", "Policy Start Date", "Customer Feedback"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    # Target
    if "Premium Amount" not in df.columns:
        raise ValueError("Target column 'Premium Amount' not found in dataset.")
    y = df["Premium Amount"]
    X = df.drop(columns=["Premium Amount"])

    # Identify categorical & numerical columns
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    # Numeric pipeline
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical pipeline
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols)
        ],
        remainder="drop"  # drop any other columns
    )

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test, preprocessor