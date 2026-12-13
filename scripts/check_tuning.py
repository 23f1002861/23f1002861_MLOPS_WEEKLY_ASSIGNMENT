import argparse
import json
import time
from pathlib import Path
from google import genai

PROJECT_ID = "iris-mlops-week1-511313"
LOCATION = "us-central1"

parser = argparse.ArgumentParser()
parser.add_argument("--wait", action="store_true", help="Poll every 60s until both jobs finish")
args = parser.parse_args()

client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)
jobs = json.loads(Path("data/tuning_jobs.json").read_text())

while True:
    endpoints = {}
    all_done = True
    for version, info in jobs.items():
        job = client.tunings.get(name=info["name"])
        state_str = str(job.state)
        print(f"[{version}] state={state_str}")
        if job.error:
            print(f"    error: {job.error}")
        if "SUCCEEDED" in state_str and job.tuned_model and job.tuned_model.endpoint:
            print(f"    model={job.tuned_model.model}")
            print(f"    endpoint={job.tuned_model.endpoint}")
            endpoints[version] = {
                "model": job.tuned_model.model,
                "endpoint": job.tuned_model.endpoint,
            }
        elif "FAILED" in state_str or "CANCELLED" in state_str:
            pass
        else:
            all_done = False

    if len(endpoints) == len(jobs):
        Path("data/tuned_endpoints.json").write_text(json.dumps(endpoints, indent=2))
        print("Saved tuned endpoints to data/tuned_endpoints.json")
        break

    if all_done or not args.wait:
        break

    print("Waiting 60s before next check...")
    time.sleep(60)
