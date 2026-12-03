# Deep Learning Repository

PyTorch-based deep learning experiments with MLflow tracking, trained on **Google Colab Pro+**.

## Colab Quickstart

```python
# Cell 1 — Mount Drive & clone repo
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/<you>/deep-learning.git /content/deep-learning
%cd /content/deep-learning

# Cell 2 — Install package (editable, all src.* imports just work)
%pip install -q -e .

# Cell 3 — Run experiment
%cd experiments/001_cifar10_cnn
%run train.py
```

## Repository Structure

```
deep-learning/
├── pyproject.toml      # PEP 621 package metadata & dependencies
├── src/                # Shared library code (models, transforms, training utils, config)
│   ├── config/         #   paths.py (env-aware Drive resolver), catalog.py (100+ datasets)
│   ├── data/           #   Loaders, transforms, augmentation, converters
│   ├── models/         #   SimpleCNN, MLP, ResNet, ViT, UNet, medical models
│   ├── training/       #   Trainer, EarlyStopping, checkpoints, schedulers, losses
│   └── utils/          #   Metrics, visualization
├── experiments/        # Reproducible training runs (train.py + config.yaml + _train.ipynb)
├── notebooks/          # Interactive notebooks (EDA, prototyping, visualization)
├── scripts/            # Utility scripts (create_experiment, batch_download, data ingestion)
├── tests/              # Unit & integration tests (pytest)
├── deploy/             # Deployment configs (Modal.com SAM2 inference)
└── docs/               # 4-Pillar documentation portal (architecture, ADRs, runbooks, quality)
```

## Documentation

Full architectural specifications, operational runbooks, and decision logs are centralized in [**`docs/`**](docs/README.md):

- 🏛️ [**Architecture**](docs/architecture/README.md): [Medallion Data Lake](docs/architecture/data_lake.md), [Google Drive 3-Pillar Storage](docs/architecture/drive_storage.md), [MLOps Platform](docs/architecture/mlops_platform.md).
- 📜 [**Decisions (ADRs)**](docs/decisions/README.md): [ADR-0001 Medallion Lake](docs/decisions/ADR-0001-medallion-data-lake-architecture.md), [ADR-0002 3-Pillar Drive Layout](docs/decisions/ADR-0002-google-drive-three-pillar-layout.md), [ADR-0003 Root Warehouses](docs/decisions/ADR-0003-lakekeeper-rustfs-root-warehouses.md).
- 🛠️ [**Runbooks**](docs/runbooks/README.md): [Colab Pro+ Training](docs/runbooks/colab_training.md), [Dataset Ingestion](docs/runbooks/dataset_ingestion.md).
- 🛡️ [**Quality & Testing**](docs/quality.md): Testing pyramid, TDD workflow, and quality gates.

## Data Lake (Medallion Architecture)

Google Drive uses the **Option A** 3-layer Lakehouse hierarchy (`Warehouse > Schema > Dataset`) directly at `My Drive/`:

| Warehouse  | Path                    | Purpose                                                                          |
| ---------- | ----------------------- | -------------------------------------------------------------------------------- |
| Landing    | `l0_landing/<schema>/`  | Raw uploads, zips, untouched files (5 schemas)                                   |
| Bronze     | `l1_bronze/<schema>/`   | Extracted immutable raw sources across 12 flat `snake_case` schemas (`clinical_*`, `benchmarks_*`, `education`) |
| Silver     | `l2_silver/<schema>/`   | Cleaned annotations, masks, & Feature Store (`l2_silver/features/`)               |
| Gold       | `l3_gold/<schema>/`     | Training-ready staging & `.tar.gz` bundles, e.g. `l3_gold/clinical_endoscopy/`   |

See [`src/config/paths.py`](src/config/paths.py) for all path constants (`ops/MANIFEST.json` stores the catalog index) and [`docs/architecture/data_lake.md`](docs/architecture/data_lake.md) for full data lake specifications.
Training-ready datasets can be consumed locally in Colab NVMe from Gold bundles or published to the [Hugging Face Hub (Distribution Layer)](#hugging-face-hub-distribution-layer) below.

## Hugging Face Hub (Distribution Layer)

**Drive = mutable working area (raw/intermediate). HF Hub = published, versioned, immutable training artifacts.**
Data crosses Drive → HF exactly once, when training-ready.

```text
Google Drive (My Drive/ root)            Hugging Face Hub (private)
├── l0_landing/   raw uploads            khangnghiem/medical-polyp-seg/
├── l1_bronze/    extracted raw          │  (dataset repo, gated: auto)
├── l2_silver/    cleaned/validated      ├── data/{train,validation,test}/
├── l3_gold/      analysis-ready    ──►  │   ├── images/  labels/  metadata.jsonl
└── ops/          MANIFEST & mlflow.db   ├── dataset.yaml  +  classes.txt
                                         └── git tag v1.0.0  ← revision-pinned
                                         khangnghiem/medical/   (model repo, per-domain)
                                         └── polyp/yolo11n-seg/1.0.0/
                                             ├── model.onnx  model-int8.onnx
                                             ├── manifest.json  model-card.md
                                                   │
                                                   ▼  snapshot_download(revision="v1.0.0")
                                            Google Colab training
```

**What lives where:**

| Stays on Drive only            | Promoted to HF Hub        |
| ------------------------------ | ------------------------- |
| Raw exports / DICOM            | Training-ready datasets   |
| Public originals               | Model releases (v-tagged) |
| ETL intermediates              |                           |
| PHI mapping                    |                           |
| Training checkpoints (scratch) | —                         |

Training checkpoints stay on Drive (`models/checkpoints/`) as scratch; only **promoted** releases land on HF.

**Consumption rules:**

- `notebooks/` (no MLflow): MAY mount Drive and read `l0_landing/`, `l1_bronze/`, and `l2_silver/` freely.
- `experiments/` formal runs (MLflow-tracked): pull training-ready data from HF Hub with pinned `revision` (or unpack verified `l3_gold/` bundles to Colab NVMe); Drive mount allowed for scratch output and MLflow tracking.
  ```python
  from huggingface_hub import snapshot_download
  snapshot_download(
      repo_id="khangnghiem/medical-polyp-seg",
      repo_type="dataset",
      revision="v1.0.0",
  )
  # or
  from datasets import load_dataset
  load_dataset("khangnghiem/medical-polyp-seg", revision="v1.0.0")
  ```
- **Releases are immutable.** New dataset version = new git tag. New model version = new version folder. Never overwrite.
- `huggingface_hub>=0.32.0` required (hf_xet chunk dedup). Token via env var, **never** committed.

**Model registry:** models are pushed to **per-domain** repos (`khangnghiem/<domain>/`) using `<task>/<arch>/<semver>/` folders. HF repo IDs allow exactly one slash, so domain = repo and everything below = folders. Folder carries the version because git tags are repo-wide.

## Development Workflow

### 1. Explore → `notebooks/{exp_name}.ipynb`

**Every experiment must be explored first.** The `notebooks/` folder maps 1:1 with `experiments/`.
Use your matched Jupyter notebook for EDA, data visualization, architecture search,
augmentation experiments, and quick prototyping. No MLflow logging, no checkpoints.
When code stabilizes, graduate reusable pieces to `src/`.

### 2. Formalize → `experiments/NNN_*/train.py`

Run `python scripts/create_experiment.py <dataset>` to scaffold from the template.
Implement `get_model()` and `get_dataloaders()`, tune `config.yaml`.
The `.py` script is the **source of truth** — config-driven, MLflow-tracked, git-diffable, and testable.
A thin `.ipynb` launcher handles Colab execution: mount Drive → `pip install -e .` → `%run train.py`.

### 3. Share → `src/`

Reusable models, transforms, and training utilities imported by both
`notebooks/` and `experiments/`. Tested via `pytest tests/`.

## MLflow Tracking

```bash
# View experiment results (locally or on Colab)
mlflow ui --backend-store-uri sqlite:///path/to/My\ Drive/ops/mlflow/mlflow.db --port 5000
```

## Environment

- **Local**: `pip install -e ".[test]"` → `pytest tests -v` (dev/debug only — training runs go to Colab)
- **Colab**: Open `train.ipynb` → Run all → Close tab. Training data is pulled from HF Hub with a pinned `revision` (or unpacked from `l3_gold/`) at notebook start (see Distribution Layer above).
