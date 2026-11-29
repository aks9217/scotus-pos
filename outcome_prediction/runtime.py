"""Keep outcome tagger resources separate from the accepted POS experiment."""

from pathlib import Path
import os
import sys


ROOT = Path(__file__).resolve().parents[1]
POS_ROOT = ROOT
MODEL_DIR = ROOT / ".outcome-models"


def configure_runtime() -> Path:
    """Configure this process only; do not change source files or system settings."""
    clone = str(POS_ROOT)
    if clone not in sys.path:
        sys.path.insert(0, clone)
    os.environ.update({
        "FLAIR_CACHE_ROOT": str(MODEL_DIR / "flair"),
        "HF_HOME": str(MODEL_DIR / "hf"),
        "TORCH_HOME": str(MODEL_DIR / "torch"),
        "NLTK_DATA": str(MODEL_DIR / "nltk_data"),
        "TOKENIZERS_PARALLELISM": "false",
    })
    import jdk4py

    java_bin = str(jdk4py.JAVA_HOME / "bin")
    os.environ["PATH"] = java_bin + os.pathsep + os.environ.get("PATH", "")
    from scotus_pos import paths

    paths.MODELS_DIR = MODEL_DIR
    return MODEL_DIR
