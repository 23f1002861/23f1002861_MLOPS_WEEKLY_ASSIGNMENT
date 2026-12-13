import json
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

OUT_DIR = Path("data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

iris = load_iris()
X, y = iris.data, iris.target
names = iris.target_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

def make_v1_prompt(row):
    sl, sw, pl, pw = row
    return f"sepal_length: {sl:.1f}, sepal_width: {sw:.1f}, petal_length: {pl:.1f}, petal_width: {pw:.1f}"

def make_v2_prompt(row):
    sl, sw, pl, pw = row
    return (
        f"A flower specimen has a sepal length of {sl:.1f} cm, "
        f"sepal width of {sw:.1f} cm, petal length of {pl:.1f} cm, "
        f"and petal width of {pw:.1f} cm. Identify the iris species."
    )

def to_gemini_sft_record(user_text, model_text):
    return {
        "contents": [
            {"role": "user", "parts": [{"text": user_text}]},
            {"role": "model", "parts": [{"text": model_text}]},
        ]
    }

def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

v1_train = [
    to_gemini_sft_record(make_v1_prompt(row), str(names[label]))
    for row, label in zip(X_train, y_train)
]
v2_train = [
    to_gemini_sft_record(make_v2_prompt(row), f"This is Iris {names[label]}.")
    for row, label in zip(X_train, y_train)
]

# Held-out test set for Task 4 evaluation
test_records = [
    {
        "label": str(names[label]),
        "v1_input": make_v1_prompt(row),
        "v1_expected": str(names[label]),
        "v2_input": make_v2_prompt(row),
        "v2_expected": f"This is Iris {names[label]}.",
    }
    for row, label in zip(X_test, y_test)
]

write_jsonl(OUT_DIR / "iris_v1_train.jsonl", v1_train)
write_jsonl(OUT_DIR / "iris_v2_train.jsonl", v2_train)
write_jsonl(OUT_DIR / "iris_test.jsonl", test_records)

print(f"Saved {len(v1_train)} train records (v1 & v2) and {len(test_records)} test records.")
