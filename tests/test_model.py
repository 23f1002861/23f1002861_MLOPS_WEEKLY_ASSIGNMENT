import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.tracking import MlflowClient
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

MODEL_NAME = "IrisClassifier"
MODEL_ALIAS = "champion"
DATA_PATH = "data/iris.csv"

FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]


def get_registered_model():
    mlflow.set_tracking_uri(
        "http://127.0.0.1:5000"
    )

    return mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    )


def test_registered_model_exists():
    client = MlflowClient(
        tracking_uri="http://127.0.0.1:5000"
    )

    version = client.get_model_version_by_alias(
        MODEL_NAME, MODEL_ALIAS
    )

    assert version.name == MODEL_NAME
    assert version.version is not None


def test_model_prediction():
    model = get_registered_model()
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    predictions = model.predict(X)

    assert len(predictions) == len(df)
    assert set(predictions).issubset(
        set(df["species"].unique())
    )


def test_model_accuracy():
    model = get_registered_model()
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df["species"]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"\nModel accuracy: {accuracy:.4f}")

    assert accuracy >= 0.80
