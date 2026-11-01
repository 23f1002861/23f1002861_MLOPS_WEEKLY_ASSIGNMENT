import pandas as pd
from feast import FeatureStore
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import joblib

REPO_PATH = "feature_repo/iris_feature_store/feature_repo"
DATA_PATH = f"{REPO_PATH}/data/iris_features.parquet"

# Load the local Feast feature store
store = FeatureStore(repo_path=REPO_PATH)

# Build entity dataframe for historical feature retrieval
source_df = pd.read_parquet(DATA_PATH)
source_df["event_timestamp"] = pd.to_datetime(
    source_df["event_timestamp"], utc=True
)

entity_df = source_df[
    ["iris_id", "event_timestamp", "species"]
].copy()

# Retrieve features from Feast
training_df = store.get_historical_features(
    entity_df=entity_df,
    features=[
        "iris_features:sepal_length",
        "iris_features:sepal_width",
        "iris_features:petal_length",
        "iris_features:petal_width",
    ],
).to_df()

feature_columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

X = training_df[feature_columns]
y = training_df["species"]

# Split data for evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train classifier
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

# Save model locally
joblib.dump(model, "iris_feast_model.joblib")

print("Feast-integrated training completed!")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Test accuracy:", round(accuracy, 4))
print("Model saved to iris_feast_model.joblib")
print("Species trained:", sorted(y.unique()))
