import os
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Connect to MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# 2. Fetch the champion model from Model Registry
model_name = "IrisClassifier"
model_alias = "champion"

model = mlflow.sklearn.load_model(
    f"models:/{model_name}@{model_alias}"
)

# Get registered model version
client = MlflowClient()
model_version = client.get_model_version_by_alias(
    model_name, model_alias
)

# 3. Load dataset
data = pd.read_csv("data/iris.csv")

X = data.drop(columns=["species"])
y = data["species"]

# 4. Recreate the same test split used during training
_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Make predictions
predictions = model.predict(X_test)

# 6. Calculate evaluation metrics
metrics = {
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(
        y_test, predictions, average="macro", zero_division=0
    ),
    "recall": recall_score(
        y_test, predictions, average="macro", zero_division=0
    ),
    "f1_score": f1_score(
        y_test, predictions, average="macro", zero_division=0
    )
}

# 7. Save predictions and metrics
os.makedirs("outputs", exist_ok=True)

results = pd.DataFrame({
    "actual_species": y_test.values,
    "predicted_species": predictions
})

results.to_csv("outputs/predictions.csv", index=False)

metrics_df = pd.DataFrame([{
    "model_name": model_name,
    "model_version": model_version.version,
    "model_alias": model_alias,
    "evaluation_rows": len(X_test),
    **metrics
}])

metrics_df.to_csv("outputs/metrics.csv", index=False)

# 8. Log evaluation results to MLflow
mlflow.set_experiment("Iris_Model_Evaluation")

with mlflow.start_run(run_name="champion_model_evaluation"):
    mlflow.log_param("model_name", model_name)
    mlflow.log_param("model_version", model_version.version)
    mlflow.log_param("model_alias", model_alias)
    mlflow.log_metrics(metrics)

    mlflow.log_artifact("outputs/predictions.csv")
    mlflow.log_artifact("outputs/metrics.csv")

# 9. Display results
print("\n========== MODEL EVALUATION ==========")
print("Model:", model_name)
print("Version:", model_version.version)
print("Alias:", model_alias)
print("Evaluation rows:", len(X_test))

for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nPredictions saved: outputs/predictions.csv")
print("Metrics saved: outputs/metrics.csv")
print("======================================")
