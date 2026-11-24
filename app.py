import os
import mlflow
import mlflow.sklearn
import pandas as pd

from flask import Flask, request, jsonify

app = Flask(__name__)

# MLflow configuration
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

MODEL_NAME = "IrisClassifier"
MODEL_ALIAS = "champion"

# Load champion model
model = mlflow.sklearn.load_model(
    "model"
)

# Expected Iris input features
FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
]


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "JSON input is required"}), 400

        if not all(feature in data for feature in FEATURES):
            return jsonify({
                "error": "Missing required features",
                "required_features": FEATURES
            }), 400

        input_data = pd.DataFrame(
            [[data[feature] for feature in FEATURES]],
            columns=FEATURES
        )

        prediction = model.predict(input_data)

        return jsonify({
            "prediction": str(prediction[0])
        }), 200

    except Exception as error:
        return jsonify({"error": str(error)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)
