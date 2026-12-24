import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

METRICS_PATH = ROOT / "results" / "app" / "metrics.json"


def load_metrics():

    with open(METRICS_PATH, "r") as file:
        return json.load(file)