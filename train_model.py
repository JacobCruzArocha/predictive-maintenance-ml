from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
from pathlib import Path

import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"
MODEL_PATH = BASE_DIR / "models" / "random_forest.joblib"

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

TARGET = "Machine failure"


def load_data():
    """Load local data or download from UCI."""

    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    url = (
        "https://archive.ics.uci.edu/static/public/"
        "601/ai4i+2020+predictive+maintenance+dataset.zip"
    )

    with urlopen(url, timeout=60) as response:
        archive = BytesIO(response.read())

    with ZipFile(archive) as dataset:
        with dataset.open("ai4i2020.csv") as csv_file:
            return pd.read_csv(csv_file)


def prepare_data(df):
    """Select features and target variable."""
    X = df[FEATURES]
    y = df[TARGET]

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )


def build_model():
    """Build preprocessing and classification pipeline."""

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "category",
                OneHotEncoder(handle_unknown="ignore"),
                ["Type"]
            )
        ],
        remainder="passthrough"
    )

    classifier = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier)
    ])


def evaluate_model(model, X_test, y_test):
    """Evaluate model performance on unseen data."""

    predictions = model.predict(X_test)

    print("\n--- Classification Report ---")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\n--- Confusion Matrix ---")
    print(confusion_matrix(y_test, predictions))

    score = balanced_accuracy_score(
        y_test,
        predictions
    )

    print(f"\nBalanced Accuracy: {score:.2%}")


def save_model(model):
    """Save the trained pipeline."""

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, MODEL_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")


def main():
    df = load_data()

    X_train, X_test, y_train, y_test = prepare_data(df)

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    model = build_model()

    print("\nTraining Random Forest model...")
    model.fit(X_train, y_train)

    evaluate_model(model, X_test, y_test)

    save_model(model)


if __name__ == "__main__":
    main()
