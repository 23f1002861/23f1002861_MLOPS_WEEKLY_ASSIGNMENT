import pandas as pd

DATA_PATH = "data/iris.csv"

def test_dataset_schema():
    df = pd.read_csv(DATA_PATH)

    expected_columns = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
        "species",
    ]

    assert list(df.columns) == expected_columns


def test_no_missing_values():
    df = pd.read_csv(DATA_PATH)
    assert not df.isnull().any().any()


def test_feature_types():
    df = pd.read_csv(DATA_PATH)

    features = df.drop(columns=["species"])
    assert all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in features.dtypes
    )


def test_iris_value_ranges():
    df = pd.read_csv(DATA_PATH)

    features = df.drop(columns=["species"])

    assert (features > 0).all().all()
    assert (features < 10).all().all()


def test_species_labels():
    df = pd.read_csv(DATA_PATH)

    expected = {"setosa", "versicolor", "virginica"}

    assert set(df["species"].unique()).issubset(expected)
