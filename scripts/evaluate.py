import argparse
import json
import os
import re
import sys
from pathlib import Path
from google import genai
from google.genai import types
from sklearn.metrics import accuracy_score, classification_report

PROJECT_ID = os.getenv("GCP_PROJECT_ID", "iris-mlops-week1-511313")
LOCATION = os.getenv("GCP_REGION", "us")
SPECIES = ["setosa", "versicolor", "virginica"]
V2_PATTERN = re.compile(r"^This is Iris (setosa|versicolor|virginica)\.$")
SPECIES_RE = re.compile(r"\b(setosa|versicolor|virginica)\b", re.IGNORECASE)


def parse_prediction(version: str, raw_text: str):
    cleaned = (raw_text or "").strip()
    if version == "v1":
        is_compliant = cleaned in SPECIES
    elif version == "v2":
        is_compliant = bool(V2_PATTERN.match(cleaned))
    else:
        raise ValueError(f"Unknown version: {version}")

    # Extract predicted species from first mention in the response
    match = SPECIES_RE.search(re.sub(r"[*_`]", "", cleaned))
    pred_label = match.group(1).lower() if match else "NON_COMPLIANT"
    return pred_label, is_compliant


def evaluate_version(client, version: str, endpoint: str, test_rows: list):
    y_true, y_pred = [], []
    compliant_count = 0
    misclassified = []
    non_compliant_samples = []

    input_key = f"{version}_input"
    expected_key = f"{version}_expected"

    for idx, row in enumerate(test_rows):
        resp = client.models.generate_content(
            model=endpoint,
            contents=row[input_key],
            config=types.GenerateContentConfig(
                temperature=0.0,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        raw_out = resp.text or ""
        pred_label, is_compliant = parse_prediction(version, raw_out)
        y_true.append(row["label"])
        y_pred.append(pred_label)
        if is_compliant:
            compliant_count += 1
        elif len(non_compliant_samples) < 3:
            non_compliant_samples.append({
                "index": idx,
                "true": row["label"],
                "expected_text": row[expected_key],
                "raw_output": raw_out[:200],
            })
        if pred_label != row["label"]:
            misclassified.append({
                "index": idx,
                "true": row["label"],
                "pred": pred_label,
                "raw_output": raw_out[:200],
            })

    acc = accuracy_score(y_true, y_pred)
    compliance_rate = compliant_count / len(test_rows)
    report_dict = classification_report(
        y_true, y_pred, labels=SPECIES, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_true, y_pred, labels=SPECIES, digits=4, zero_division=0
    )
    return {
        "accuracy": acc,
        "format_compliance_rate": compliance_rate,
        "compliant_count": compliant_count,
        "total": len(test_rows),
        "per_class": {s: report_dict[s] for s in SPECIES},
        "report_text": report_text,
        "misclassified": misclassified,
        "non_compliant_samples": non_compliant_samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-accuracy", type=float, default=0.0, help="Fail if accuracy < threshold")
    args = parser.parse_args()

    endpoints_file = Path("data/tuned_endpoints.json")
    endpoints_data = json.loads(endpoints_file.read_text()) if endpoints_file.exists() else {}

    v1_endpoint = os.getenv("V1_ENDPOINT") or endpoints_data.get("v1", {}).get("endpoint")
    v2_endpoint = os.getenv("V2_ENDPOINT") or endpoints_data.get("v2", {}).get("endpoint")
    if not v1_endpoint or not v2_endpoint:
        raise RuntimeError("Missing v1/v2 endpoints. Run check_tuning.py or set V1_ENDPOINT/V2_ENDPOINT.")

    test_rows = [json.loads(line) for line in Path("data/iris_test.jsonl").read_text().splitlines() if line.strip()]
    client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)

    results = {}
    for version, ep in [("v1", v1_endpoint), ("v2", v2_endpoint)]:
        print(f"\n=== Evaluating {version} ({ep}) on {len(test_rows)} test samples ===")
        res = evaluate_version(client, version, ep, test_rows)
        results[version] = res
        print(f"Classification Accuracy: {res['accuracy']:.4f} ({res['accuracy']*100:.2f}%)")
        print(f"Format Compliance Rate:  {res['format_compliance_rate']:.4f} ({res['compliant_count']}/{res['total']})")
        print("\nPer-class Precision & Recall:")
        print(res["report_text"])
        if res["misclassified"]:
            print(f"Misclassified samples ({len(res['misclassified'])}):")
            for m in res["misclassified"]:
                print(f"  Sample {m['index']}: true={m['true']} pred={m['pred']} | raw={m['raw_output']!r}")

    print("\n=== Side-by-Side Summary (v1 vs v2) ===")
    print(f"{'Metric':<25} {'v1 (Raw)':<15} {'v2 (Natural Lang)':<18}")
    print("-" * 58)
    print(f"{'Classification Accuracy':<25} {results['v1']['accuracy']:<15.4f} {results['v2']['accuracy']:<18.4f}")
    print(f"{'Format Compliance':<25} {results['v1']['format_compliance_rate']:<15.4f} {results['v2']['format_compliance_rate']:<18.4f}")

    Path("data/eval_results.json").write_text(json.dumps(results, indent=2))

    if args.min_accuracy > 0:
        for ver in ("v1", "v2"):
            if results[ver]["accuracy"] < args.min_accuracy:
                print(f"ERROR: {ver} accuracy {results[ver]['accuracy']:.4f} < {args.min_accuracy}")
                sys.exit(1)


if __name__ == "__main__":
    main()
