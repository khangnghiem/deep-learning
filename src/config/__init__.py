"""
Shared configuration for ML repos.

Public API re-exports for convenient imports:
    from src.config import BRONZE, DATASETS, setup_mlflow
"""

# Path configuration
from src.config.paths import (
    IN_COLAB,
    DRIVE,
    DATA,
    DATA_LAKE,
    LANDING,
    BRONZE,
    BRONZE_ROOT,
    KNOWN_CATEGORIES,
    KNOWN_SCHEMAS,
    BRONZE_CLINICAL_AUDIO,
    BRONZE_CLINICAL_ENDOSCOPY,
    BRONZE_CLINICAL_PATHOLOGY,
    BRONZE_CLINICAL_RADIOLOGY,
    BRONZE_CLINICAL_TABULAR,
    BRONZE_CLINICAL_ULTRASOUND,
    BRONZE_AUDIO,
    BRONZE_EDUCATION,
    BRONZE_MEDICAL,
    BRONZE_TABULAR,
    BRONZE_TEXT,
    BRONZE_TIMESERIES,
    BRONZE_VIDEO,
    BRONZE_VISION,
    # Legacy aliases
    BRONZE_DETECTION,
    BRONZE_GENERATIVE,
    BRONZE_NLP,
    SILVER,
    SILVER_CLINICAL_ENDOSCOPY,
    SILVER_CLINICAL_PATHOLOGY,
    GOLD,
    GOLD_CLINICAL_ENDOSCOPY,
    FEATURES,
    FEATURE_STORE,
    OPS,
    MLFLOW_DIR,
    MLFLOW_TRACKING_URI,
    MLFLOW_ARTIFACTS,
    MODELS,
    PRETRAINED,
    CHECKPOINTS,
    TRAINED,
    REGISTRY,
    REPOS,
    get_bronze_path,
    get_all_bronze_paths,
    get_silver_path,
    get_gold_path,
    get_drive_root,
    setup_mlflow,
    get_env_info,
)

# Dataset catalog
from src.config.catalog import (
    DATASETS,
    TOTAL_DATASETS,
    download_dataset,
    list_datasets,
    _parse_size,
)

# Manifest management
from src.config.manifest import (
    MANIFEST_PATH,
    resolve_manifest_path,
    load_manifest,
    generate_manifest,
    update_manifest_entry,
    get_manifest_datasets,
    StaleManifestError,
)

# Constants
from src.config.constants import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    CIFAR_MEAN,
    CIFAR_STD,
    MNIST_MEAN,
    MNIST_STD,
)
