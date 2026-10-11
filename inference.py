import os
import tempfile
from datetime import datetime, timezone

import joblib
import pandas as pd
from google.cloud import storage
from sklearn.metrics import accuracy_score

BUCKET_NAME = "iris-mlops-week1-23f1002861-2026"

client = storage.Client()
bucket = client.bucket(BUCKET_NAME)

# Find the latest trained model
model_blobs = list(
    client.list_blobs(BUCKET_NAME, prefix="artifacts/train_")
)
model_blobs = [
    b for b in model_blobs if b.name.endswith("/model.joblib")
]

if not model_blobs:
    raise RuntimeError("No trained model found in GCS.")

latest_model_blob = max(model_blobs, key=lambda b: b.time_created)

# Download the model
with tempfile.TemporaryDirectory() as temp_dir:
    model_path = os.path.join(temp_dir, "model.joblib")
    latest_model_blob.download_to_filename(model_path)
    model = joblib.load(model_path)

    # Download evaluation data
    eval_blob = bucket.blob("data/eval.csv")
    eval_path = os.path.join(temp_dir, "eval.csv")
    eval_blob.download_to_filename(eval_path)
    eval_df = pd.read_csv(eval_path)

    X_eval = eval_df.drop(columns=["species"])
    y_eval = eval_df["species"]

    # Make predictions
    predictions = model.predict(X_eval)
    accuracy = accuracy_score(y_eval, predictions)

    results = pd.DataFrame({
        "actual_species": y_eval,
        "predicted_species": predictions,
    })

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    prefix = f"artifacts/inference_{timestamp}"

    results_path = os.path.join(temp_dir, "predictions.csv")
    results.to_csv(results_path, index=False)

    bucket.blob(
        f"{prefix}/predictions.csv"
    ).upload_from_filename(results_path)

    metrics = pd.DataFrame([{
        "timestamp_utc": timestamp,
        "model_gcs_path": f"gs://{BUCKET_NAME}/{latest_model_blob.name}",
        "evaluation_rows": len(eval_df),
        "accuracy": accuracy,
    }])

    metrics_path = os.path.join(temp_dir, "metrics.csv")
    metrics.to_csv(metrics_path, index=False)

    bucket.blob(
        f"{prefix}/metrics.csv"
    ).upload_from_filename(metrics_path)

print("Inference completed successfully.")
print("Model used:", latest_model_blob.name)
print("Evaluation rows:", len(eval_df))
print("Accuracy:", round(accuracy, 4))
print("Results folder:", f"gs://{BUCKET_NAME}/{prefix}/")
