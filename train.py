import os
import tempfile
from datetime import datetime, timezone

import joblib
import pandas as pd
from google.cloud import storage
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

BUCKET_NAME = "iris-mlops-week1-23f1002861-2026"

client = storage.Client()
bucket = client.bucket(BUCKET_NAME)

# Download training data from GCS
blob = bucket.blob("data/train.csv")
with tempfile.NamedTemporaryFile(suffix=".csv") as f:
    blob.download_to_filename(f.name)
    train_df = pd.read_csv(f.name)

X_train = train_df.drop(columns=["species"])
y_train = train_df["species"]

# Train the model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Create a unique timestamped artifact folder
timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
artifact_prefix = f"artifacts/train_{timestamp}"

# Save and upload the model
with tempfile.TemporaryDirectory() as temp_dir:
    model_path = os.path.join(temp_dir, "model.joblib")
    joblib.dump(model, model_path)
    bucket.blob(f"{artifact_prefix}/model.joblib").upload_from_filename(model_path)

# Save and upload training metadata
metadata = pd.DataFrame([{
    "timestamp_utc": timestamp,
    "training_rows": len(train_df),
    "model": "DecisionTreeClassifier",
    "training_accuracy": accuracy_score(y_train, model.predict(X_train)),
}])

with tempfile.NamedTemporaryFile(mode="w", suffix=".csv") as f:
    metadata.to_csv(f.name, index=False)
    bucket.blob(f"{artifact_prefix}/metadata.csv").upload_from_filename(f.name)

print("Training completed successfully.")
print("Artifact folder:", f"gs://{BUCKET_NAME}/{artifact_prefix}/")
print("Training rows:", len(train_df))
