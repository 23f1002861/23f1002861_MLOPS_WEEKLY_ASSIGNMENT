import joblib
import pandas as pd
from sklearn.metrics import accuracy_score

MODEL_PATH = "models/iris_model.joblib"
DATA_PATH = "data/iris.csv"

FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

def test_model_file_exists():
    import os
    assert os.path.exists(MODEL_PATH)


def test_model_prediction():
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    predictions = model.predict(X)

    assert len(predictions) == len(df)
    assert set(predictions).issubset(set(df["species"].unique()))


def test_model_accuracy():
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df["species"]

    predictions = model.predict(X)
    accuracy = accuracy_score(y, predictions)

    print(f"\nModel accuracy: {accuracy:.4f}")

    assert accuracy >= 0.80
