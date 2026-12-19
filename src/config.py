"""Shared paths and settings for the Kiswahili sentiment project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
MODELS = ROOT / "models"

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

# Main base model: AfroXLMR-base (XLM-R adapted to 17 African languages incl. Swahili)
DEFAULT_MODEL = "Davlan/afro-xlmr-base"
SEED = 42

# Final model: AfroXLMR-base fine-tuned with plain (unweighted) cross-entropy, the best run on the test set
BEST_RUN = "afroxlmr_base_noweights"
HF_MODEL_ID = "kathembo-tsongo/afroxlmr-swahili-sentiment"

for _p in (DATA_PROCESSED, RESULTS, FIGURES, MODELS):
    _p.mkdir(parents=True, exist_ok=True)
