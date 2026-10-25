from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureView, Field, FileSource, Project
from feast.types import Float32, Int64, String
from feast.value_type import ValueType

project = Project(
    name="iris_feature_store",
    description="Feast feature store for the Iris classification pipeline",
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "iris_data_adapted_for_feast.csv"

iris = Entity(
    name="iris_id",
    join_keys=["iris_id"],
    value_type=ValueType.INT64,
    description="Identifier for an Iris sample",
)

iris_source = FileSource(
    name="iris_source",
    path="data/iris_features.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

iris_features = FeatureView(
    name="iris_features",
    entities=[iris],
    ttl=timedelta(days=3650),
    schema=[
        Field(name="sepal_length", dtype=Float32),
        Field(name="sepal_width", dtype=Float32),
        Field(name="petal_length", dtype=Float32),
        Field(name="petal_width", dtype=Float32),
        Field(name="species", dtype=String),
    ],
    source=iris_source,
    online=True,
    tags={"project": "iris_classification"},
)
