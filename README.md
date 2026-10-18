# Week 2: Integrating DVC into the Iris ML Pipeline

## Objective
This project demonstrates Data Version Control (DVC) for managing Iris dataset versions and trained machine learning models, with Google Cloud Storage (GCS) as the DVC remote.

## Tools Used
- Python
- Pandas
- Scikit-learn
- DVC
- DVC Google Cloud Storage plugin (`dvc-gs`)
- Git and GitHub
- Google Cloud Platform

## Files
- `train_versioned.py`: Trains a Decision Tree classifier using `data/iris.csv`, evaluates accuracy, and saves the model to `models/iris_model.joblib`.
- `data/iris.csv.dvc`: DVC pointer for the Iris dataset.
- `models/iris_model.joblib.dvc`: DVC pointer for the trained model.
- `.dvc/config`: DVC configuration, including the default GCS remote.
- `data/.gitignore` and `models/.gitignore`: Prevent actual data and model artifacts from being added to Git.

## Dataset and Model Versions
The assignment simulates data arriving in three iterations.

| Version | Dataset rows | Training rows | Testing rows |
|---|---:|---:|---:|
| Version 1 | 150 | 120 | 30 |
| Version 2 | 165 | 132 | 33 |
| Version 3 | 180 | 144 | 36 |

The observed test accuracy was 93.33% for Version 1 and 94.44% for Version 3. The Version 2 result should be taken from its training output.

## DVC Remote
The default DVC remote is configured in Google Cloud Storage. The actual dataset and model files are stored through DVC, while Git tracks the lightweight `.dvc` pointer files.

## Reproducing the Workflow
1. Clone the repository and switch to the `week_2` branch.
2. Install the required Python packages, DVC, and the DVC GCS plugin.
3. Ensure Google Cloud authentication and permissions allow access to the configured GCS bucket.
4. Run `dvc pull` to retrieve the versioned dataset and model files.
5. Run `python train_versioned.py` to train and evaluate the model.
6. Use Git history to select the desired `.dvc` pointer files, then run `dvc checkout` to restore the corresponding files.

## Version Switching Demonstration
Three dataset versions were demonstrated:
- Version 1: 150 rows
- Version 2: 165 rows
- Version 3: 180 rows

After restoring each version, the dataset row count was checked in the terminal. The latest Version 3 was restored at the end.

## Storage and Version Control
Actual dataset and model binaries are not intended to be committed to GitHub. Git tracks the scripts, configuration, and `.dvc` pointer files, while DVC stores the actual file contents in GCS.

## Repository
Branch: `week_2`
