import itertools
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# 1. Configure MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Iris_Hyperparameter_Tuning")

# 2. Load DVC-tracked dataset
data = pd.read_csv("data/iris.csv")

X = data.drop(columns=["species"])
y = data["species"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Define hyperparameter combinations
max_depth_values = [2, 3, 5, None]
min_samples_split_values = [2, 5, 10]

best_accuracy = -1
best_run_id = None

# 5. Run experiments
for max_depth, min_samples_split in itertools.product(
    max_depth_values, min_samples_split_values
):

    with mlflow.start_run(
        run_name=f"depth_{max_depth}_split_{min_samples_split}"
    ) as run:

        model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        # Evaluation metrics
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, average="macro", zero_division=0
        )
        recall = recall_score(
            y_test, predictions, average="macro", zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, average="macro", zero_division=0
        )

        # Log parameters and metrics
        mlflow.log_param("max_depth", str(max_depth))
        mlflow.log_param("min_samples_split", min_samples_split)

        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        # Log trained model as an MLflow artifact
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=X_test.head(5),
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        # Log classification report
        report = classification_report(
            y_test, predictions, zero_division=0
        )
        mlflow.log_text(report, "classification_report.txt")

        print(
            f"Run: {run.info.run_id} | "
            f"Depth: {max_depth} | "
            f"Split: {min_samples_split} | "
            f"Accuracy: {accuracy:.4f}"
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_run_id = run.info.run_id

# 6. Register the best model
model_uri = f"runs:/{best_run_id}/model"

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name="IrisClassifier"
)

# Assign champion alias to the best model version
client = MlflowClient()
client.set_registered_model_alias(
    name="IrisClassifier",
    alias="champion",
    version=registered_model.version
)

print("\n========== BEST MODEL ==========")
print("Best accuracy:", best_accuracy)
print("Best run ID:", best_run_id)
print("Registered model: IrisClassifier")
print("Registered version:", registered_model.version)
print("Model alias: champion")
print("================================")
