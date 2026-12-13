import json
from pathlib import Path
from google import genai
from google.genai import types

PROJECT_ID = "iris-mlops-week1-511313"
LOCATION = "us-central1"
BASE_MODEL = "gemini-3.5-flash"  # cost-efficient Gemini Flash model
EPOCHS = 3
LR_MULTIPLIER = 1.0

DATASETS = {
    "v1": "gs://iris-mlops-week10-23f1002861-2026/v1/iris_v1_train.jsonl",
    "v2": "gs://iris-mlops-week10-23f1002861-2026/v2/iris_v2_train.jsonl",
}

client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)

jobs = {}
for version, gcs_uri in DATASETS.items():
    print(f"Submitting tuning job for {version} ({gcs_uri})...")
    job = client.tunings.tune(
        base_model=BASE_MODEL,
        training_dataset=types.TuningDataset(gcs_uri=gcs_uri),
        config=types.CreateTuningJobConfig(
            tuned_model_display_name=f"iris-gemini-{version}",
            epoch_count=EPOCHS,
            learning_rate_multiplier=LR_MULTIPLIER,
        ),
    )
    jobs[version] = {"name": job.name, "state": str(job.state)}
    print(f"  -> Job created: {job.name} (state: {job.state})")

Path("data/tuning_jobs.json").write_text(json.dumps(jobs, indent=2))
print("Saved job IDs to data/tuning_jobs.json")
