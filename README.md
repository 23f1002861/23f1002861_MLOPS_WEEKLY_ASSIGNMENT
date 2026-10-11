# Week 1: Iris ML Pipeline on Google Cloud

## Objective
Build and execute a machine-learning pipeline on Google Cloud using the Iris dataset. The pipeline trains a Decision Tree classifier, stores timestamped artifacts in Google Cloud Storage (GCS), and performs inference using the saved model.

## Files
- `train.py` — Downloads the training data from GCS, trains the Decision Tree classifier, and uploads the model and training metadata to a timestamped artifact folder.
- `inference.py` — Loads the trained model and evaluation data from GCS, generates predictions, calculates accuracy, and uploads predictions and metrics to a timestamped folder.
- `data/raw/iris.csv` — Original Iris dataset supplied with the course resources.
- `reference notebook.ipynb` — Course-provided reference notebook.

## GCS Data
- Training data: `gs://iris-mlops-week1-23f1002861-2026/data/train.csv`
- Evaluation data: `gs://iris-mlops-week1-23f1002861-2026/data/eval.csv`

## Execution
Run the scripts from the repository directory:

```bash
python train.py
python inference.py
```

The scripts use the Google Cloud credentials available to the execution environment. Ensure the active service account has the required access to the GCS bucket.

## Demonstrated Results
Two training runs and two inference runs completed successfully. Each run created a timestamped artifact folder in GCS containing model/metadata or predictions/metrics, as applicable. Each inference run evaluated 30 rows and achieved 93.33% accuracy.

## Dependencies
- `google-cloud-storage`
- `scikit-learn`
- `pandas`
- `joblib`
