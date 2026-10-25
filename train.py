
import os
import tempfile
from datetime import datetime, timezone

import joblib
import pandas as pd
from google.cloud import storage
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BUCKET_NAME = "iris-mlops-week3-23f1002861-2026"

client = storage.Client()
bucket = client.bucket(BUCKET_NAME)

# Download the dataset from GCS
blob = bucket.blob("iris_data_adapted_for_feast.csv")

with tempfile.NamedTemporaryFile(suffix=".csv") as f:
    blob.download_to_filename(f.name)
    df = pd.read_csv(f.name)

# Select the four model features and target
features = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

df = df[features + ["species"]].dropna()

X = df[features]
y = df["species"]

# Split data: 80% training, 20% evaluation
X_train, X_eval, y_train, y_eval = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Save evaluation data for inference
eval_df = X_eval.copy()
eval_df["species"] = y_eval
eval_df.to_csv("eval.csv", index=False)

bucket.blob("data/eval.csv").upload_from_filename("eval.csv")

# Train only on the training split
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Evaluate on held-out rows
eval_predictions = model.predict(X_eval)
eval_accuracy = accuracy_score(y_eval, eval_predictions)

# Create a timestamped artifact folder
timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
artifact_prefix = f"artifacts/train_{timestamp}"

with tempfile.TemporaryDirectory() as temp_dir:
    # Save and upload model
    model_path = os.path.join(temp_dir, "model.joblib")
    joblib.dump(model, model_path)
    bucket.blob(
        f"{artifact_prefix}/model.joblib"
    ).upload_from_filename(model_path)

    # Save and upload training metadata
    metadata = pd.DataFrame([{
        "timestamp_utc": timestamp,
        "training_rows": len(X_train),
        "evaluation_rows": len(X_eval),
        "model": "DecisionTreeClassifier",
        "training_accuracy": accuracy_score(
            y_train, model.predict(X_train)
        ),
        "evaluation_accuracy": eval_accuracy,
    }])

    metadata_path = os.path.join(temp_dir, "metadata.csv")
    metadata.to_csv(metadata_path, index=False)
    bucket.blob(
        f"{artifact_prefix}/metadata.csv"
    ).upload_from_filename(metadata_path)

print("Training completed successfully.")
print("Artifact folder:", f"gs://{BUCKET_NAME}/{artifact_prefix}/")
print("Training rows:", len(X_train))
print("Evaluation rows:", len(X_eval))
print("Training accuracy:", round(
    accuracy_score(y_train, model.predict(X_train)), 4
))
print("Evaluation accuracy:", round(eval_accuracy, 4))
print("Evaluation dataset uploaded to GCS: data/eval.csv")
