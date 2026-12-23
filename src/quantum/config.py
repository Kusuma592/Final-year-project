from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "dataset" / "processed"
MODEL_DIR = ROOT / "models" / "quantum"
RESULT_DIR = ROOT / "results" / "quantum"

NUM_REGIONS = 64
REGION_FEATURES = 9
NUM_QUBITS = 3
NUM_CLASSES = 6
DEFAULT_LAYERS = 2
SEED = 42

def ensure_dirs():
    for path in (MODEL_DIR, RESULT_DIR,
                 RESULT_DIR / "training",
                 RESULT_DIR / "features",
                 RESULT_DIR / "circuit",
                 RESULT_DIR / "reports"):
        path.mkdir(parents=True, exist_ok=True)
