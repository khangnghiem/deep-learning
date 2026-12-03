"""
Environment-aware path configuration for multi-environment ML workflows.

Supports:
- Google Colab (Web)
- Google Colab VSCode Extension
- Local macOS / Windows development

All path constants use dynamic resolution with Option A preference and legacy fallback:
- Option A root warehouses: l0_landing/, l1_bronze/, l2_silver/, l3_gold/ at Drive root
- Legacy fallback: data/ (or data_lake/) with 0_/00_ layer prefixes and 01_bronze_<cat>
- models/checkpoints/ (preferred) or models/trained/ (legacy)

Usage:
    from src.config.paths import BRONZE, MLFLOW_TRACKING_URI
    import mlflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the repo root (2 levels up from src/config/)
_REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_REPO_ROOT / ".env", override=False)

# =============================================================================
# Environment Detection
# =============================================================================


def _is_colab() -> bool:
    """Detect if running in Google Colab."""
    if "google.colab" in sys.modules:
        return True
    if Path("/content/drive").exists():
        return True
    return False


IN_COLAB = _is_colab()


def get_drive_root() -> Path:
    """Determine the Google Drive root based on execution environment."""
    if "DRIVE_ROOT" in os.environ:
        return Path(os.environ["DRIVE_ROOT"])

    if IN_COLAB:
        colab_drive = Path("/content/drive/MyDrive")
        if colab_drive.exists():
            return colab_drive
        raise FileNotFoundError(
            "Drive not mounted. Run: from google.colab import drive; drive.mount('/content/drive')"
        )

    win_path = Path("G:/My Drive")
    if win_path.exists():
        return win_path

    raise FileNotFoundError(
        "Google Drive not found at default locations. "
        "Set DRIVE_ROOT in .env or environment variable."
    )


DRIVE = get_drive_root()

# =============================================================================
# Internal Resolution Helpers
# =============================================================================

_OPTION_A_WAREHOUSES = ("l0_landing", "l1_bronze", "l2_silver", "l3_gold")


def _resolve_dir(parent: Path, new_name: str, legacy_name: str) -> Path:
    """Resolve a directory preferring new_name, falling back to legacy_name."""
    new = parent / new_name
    if new.exists():
        return new
    legacy = parent / legacy_name
    if legacy.exists():
        return legacy
    return new  # Default for fresh installs


def _resolve_data_root(drive: Path) -> Path:
    """Resolve Medallion data root: prefer Option A root warehouses, fall back to data/ or data_lake/."""
    if any((drive / wh).exists() for wh in _OPTION_A_WAREHOUSES):
        return drive
    for legacy in ("data", "data_lake"):
        candidate = drive / legacy
        if candidate.exists():
            return candidate
    return drive  # Option A default for fresh installs


def _resolve_layer(
    root: Path,
    new_prefix: str,
    legacy_prefix: str,
    name: str,
    *extra_legacy_prefixes: str,
) -> Path:
    """Resolve a Medallion layer directory checking prefixes in priority order."""
    for pfx in (new_prefix, legacy_prefix, *extra_legacy_prefixes):
        candidate = root / f"{pfx}_{name}"
        if candidate.exists():
            return candidate
    return root / f"{new_prefix}_{name}"


# =============================================================================
# Data Lake (Medallion Architecture — Option A Root Warehouses)
# =============================================================================

_data_lake_root = None

# 1. Check config.yaml override
try:
    config_path = _REPO_ROOT / "config.yaml"
    if config_path.exists():
        import yaml

        with open(config_path) as f:
            cf = yaml.safe_load(f)
            if cf and "data" in cf and "root" in cf["data"]:
                _data_lake_root = str(cf["data"]["root"]).strip() or None
except Exception:
    pass

# 2. Check environment variable override
_env_data_lake_dir = os.environ.get("DATA_LAKE_DIR")
if _env_data_lake_dir is not None:
    _data_lake_root = _env_data_lake_dir.strip() or None

# 3. Dynamic resolution (Option A Drive root preferred, legacy wrapper fallback)
DATA = (DRIVE / _data_lake_root) if _data_lake_root else _resolve_data_root(DRIVE)
DATA_LAKE = DATA  # Backward-compatible alias

# Resolve Medallion warehouses (Option A 'l0_'..'l3_' > '0_'..'3_' > '00_'..'03_')
LANDING = _resolve_layer(DATA, "l0", "0", "landing", "00")
BRONZE = _resolve_layer(DATA, "l1", "1", "bronze", "01")
BRONZE_ROOT = BRONZE
SILVER = _resolve_layer(DATA, "l2", "2", "silver", "02")
GOLD = _resolve_layer(DATA, "l3", "3", "gold", "03")

# Feature Store (Offline representations in Silver: CLIP, DINOv2, SAM embeddings & clinical features)
FEATURES = SILVER / "features"
FEATURE_STORE = FEATURES

# Option A flat schemas under l1_bronze/
KNOWN_SCHEMAS = [
    "benchmarks_audio",
    "benchmarks_tabular",
    "benchmarks_text",
    "benchmarks_timeseries",
    "benchmarks_vision",
    "clinical_audio",
    "clinical_endoscopy",
    "clinical_pathology",
    "clinical_radiology",
    "clinical_tabular",
    "clinical_ultrasound",
    "education",
]
KNOWN_CATEGORIES = KNOWN_SCHEMAS

_CATEGORY_ALIASES = {
    "vision": "benchmarks_vision",
    "detection": "benchmarks_vision",
    "generative": "benchmarks_vision",
    "audio": "benchmarks_audio",
    "text": "benchmarks_text",
    "nlp": "benchmarks_text",
    "tabular": "benchmarks_tabular",
    "timeseries": "benchmarks_timeseries",
    "medical": "clinical_endoscopy",
    "video": "clinical_endoscopy",
    "endoscopy": "clinical_endoscopy",
    "ultrasound": "clinical_ultrasound",
    "radiology": "clinical_radiology",
    "pathology": "clinical_pathology",
    "education": "education",
}


def get_bronze_path(category: str) -> Path:
    """Get the bronze layer path for an Option A schema or legacy category alias."""
    cat = category.lower()
    hierarchical = BRONZE / cat
    if hierarchical.exists():
        return hierarchical

    remapped = _CATEGORY_ALIASES.get(cat, cat)
    aliased = BRONZE / remapped
    if aliased.exists():
        return aliased

    # Legacy flat: try both '01_bronze_<cat>' and '1_bronze_<cat>'
    for pfx in ("01", "1"):
        for candidate_cat in (cat, remapped):
            legacy = DATA / f"{pfx}_bronze_{candidate_cat}"
            if legacy.exists():
                return legacy
    return aliased


def get_silver_path(category: str = None) -> Path:
    """Get the silver layer path, optionally scoped to a schema/category."""
    if not category:
        return SILVER
    cat = category.lower()
    hierarchical = SILVER / cat
    return hierarchical if hierarchical.exists() else SILVER


def get_gold_path(category: str = None) -> Path:
    """Get the gold layer path, optionally scoped to a schema/category."""
    if not category:
        return GOLD
    cat = category.lower()
    hierarchical = GOLD / cat
    return hierarchical if hierarchical.exists() else GOLD


def get_all_bronze_paths() -> list:
    """Return list of all bronze schema paths (Option A or legacy)."""
    paths = []
    if BRONZE.exists():
        for d in BRONZE.iterdir():
            if d.is_dir():
                paths.append(d)
    if DATA.exists():
        for d in DATA.iterdir():
            if d.is_dir() and (d.name.startswith("01_bronze_") or d.name.startswith("1_bronze_")):
                if d not in paths:
                    paths.append(d)
    if not paths:
        paths = [BRONZE / schema for schema in KNOWN_SCHEMAS]
    return sorted(list(set(paths)))


# Option A Bronze schema constants
BRONZE_CLINICAL_ENDOSCOPY = get_bronze_path("clinical_endoscopy")
BRONZE_CLINICAL_ULTRASOUND = get_bronze_path("clinical_ultrasound")
BRONZE_CLINICAL_RADIOLOGY = get_bronze_path("clinical_radiology")
BRONZE_CLINICAL_PATHOLOGY = get_bronze_path("clinical_pathology")
BRONZE_CLINICAL_TABULAR = get_bronze_path("clinical_tabular")
BRONZE_CLINICAL_AUDIO = get_bronze_path("clinical_audio")
BRONZE_EDUCATION = get_bronze_path("education")
BRONZE_VISION = get_bronze_path("benchmarks_vision")
BRONZE_AUDIO = get_bronze_path("benchmarks_audio")
BRONZE_TEXT = get_bronze_path("benchmarks_text")
BRONZE_TABULAR = get_bronze_path("benchmarks_tabular")
BRONZE_TIMESERIES = get_bronze_path("benchmarks_timeseries")

# Backward-compatible aliases
BRONZE_MEDICAL = BRONZE_CLINICAL_ENDOSCOPY
BRONZE_DETECTION = BRONZE_VISION
BRONZE_GENERATIVE = BRONZE_VISION
BRONZE_NLP = BRONZE_TEXT
BRONZE_VIDEO = BRONZE_CLINICAL_ENDOSCOPY

# Silver & Gold convenience schema paths
SILVER_CLINICAL_ENDOSCOPY = SILVER / "clinical_endoscopy"
SILVER_CLINICAL_PATHOLOGY = SILVER / "clinical_pathology"
GOLD_CLINICAL_ENDOSCOPY = GOLD / "clinical_endoscopy"

_BRONZE_CATEGORY_PATHS = {schema: get_bronze_path(schema) for schema in KNOWN_SCHEMAS}

LEGACY_BRONZE = BRONZE_VISION

# =============================================================================
# ML Ops (Active Tooling)
# =============================================================================

OPS = DRIVE / "ops"

# =============================================================================
# MLflow (kept in ops)
# =============================================================================

MLFLOW_DIR = OPS / "mlflow"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DIR / 'mlflow.db'}"
MLFLOW_ARTIFACTS = MLFLOW_DIR / "artifacts"

# =============================================================================
# Models
# =============================================================================

MODELS = DRIVE / "models"
PRETRAINED = MODELS / "pretrained"

# Resolve checkpoints: prefer 'checkpoints/', fall back to 'trained/'
CHECKPOINTS = _resolve_dir(MODELS, "checkpoints", "trained")
TRAINED = CHECKPOINTS  # Backward-compatible alias

REGISTRY = MODELS / "registry"

# =============================================================================
# Repos
# =============================================================================

REPOS = DRIVE / "repos"

# =============================================================================
# Utility Functions
# =============================================================================


def setup_mlflow():
    """Configure MLflow with Drive-based tracking."""
    import mlflow

    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    MLFLOW_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    os.environ.setdefault("MLFLOW_DEFAULT_ARTIFACT_ROOT", str(MLFLOW_ARTIFACTS))
    return mlflow


def get_env_info() -> dict:
    """Return current environment configuration."""
    return {
        "in_colab": IN_COLAB,
        "drive": str(DRIVE),
        "data": str(DATA),
        "data_lake": str(DATA_LAKE),
        "landing": str(LANDING),
        "bronze": str(BRONZE),
        "silver": str(SILVER),
        "gold": str(GOLD),
        "checkpoints": str(CHECKPOINTS),
        "mlflow_uri": MLFLOW_TRACKING_URI,
    }


if __name__ == "__main__":
    print("Environment Configuration:")
    for k, v in get_env_info().items():
        print(f"  {k}: {v}")
