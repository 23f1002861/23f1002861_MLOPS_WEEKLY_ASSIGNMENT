import pandas as pd
from feast import FeatureStore

REPO_PATH = "."
DATA_PATH = "data/iris_features.parquet"

FEATURES = [
    "iris_features:sepal_length",
    "iris_features:sepal_width",
    "iris_features:petal_length",
    "iris_features:petal_width",
]


def main():
    store = FeatureStore(repo_path=REPO_PATH)

    print("1. Checking Iris source data")
    source_df = pd.read_parquet(DATA_PATH)
    source_df["event_timestamp"] = pd.to_datetime(
        source_df["event_timestamp"], utc=True
    )
    print("Rows:", len(source_df))
    print("Columns:", list(source_df.columns))

    print("\n2. Retrieving historical features from Feast")
    entity_df = source_df[["iris_id", "event_timestamp", "species"]].copy()
    training_df = store.get_historical_features(
        entity_df=entity_df,
        features=FEATURES,
    ).to_df()

    print("Historical rows:", len(training_df))
    print(training_df[["iris_id", "species"]].head())

    print("\n3. Retrieving online features")
    entity_id = int(source_df.iloc[-1]["iris_id"])
    online = store.get_online_features(
        features=FEATURES,
        entity_rows=[{"iris_id": entity_id}],
    ).to_dict()

    print("Iris ID:", entity_id)
    for key, values in online.items():
        print(f"{key}: {values}")

    print("\nIris Feast workflow completed.")


if __name__ == "__main__":
    main()
