# Medallion Data Lake Architecture & Feature Store

> The authoritative specification for the 4-tier Option A Medallion Lakehouse (`Warehouse > Schema > Dataset`), offline Feature Store, and model-ready bundle packaging.

---

## 1. Overview & Core Philosophy

The Data Lake is hosted at the root of Google Drive as **4 root-level Medallion warehouses** structured strictly as **`Warehouse > Schema > Dataset`** (`snake_case`) for 1:1 alignment with future **Apache Iceberg + Lakekeeper + RustFS** catalogs and high-throughput training on Google Colab Pro+:

```text
Google Drive (My Drive/)
├── ops/
│   └── MANIFEST.json                          # Single source of truth catalog (SHA-256, paths, counts)
│
├── l0_landing/                                # Warehouse 0 — Ephemeral Staging (5 schemas)
│   ├── benchmarks_audio/
│   ├── benchmarks_vision/
│   ├── clinical_endoscopy/                    # Raw uploads + collaborator shared/, shared_thinh/
│   ├── clinical_ultrasound/
│   │   └── FETAL_PLANES_ZENODO.zip
│   └── education/
│
├── l1_bronze/                                 # Warehouse 1 — Immutable Raw Sources (12 flat schemas)
│   ├── benchmarks_audio/
│   │   └── esc50/
│   │       ├── SOURCE.yaml                    # Provenance: URL, license, date, original checksum
│   │       └── raw/audio/*.wav
│   ├── benchmarks_tabular/
│   │   └── titanic/
│   │       ├── SOURCE.yaml
│   │       └── raw/train.csv
│   ├── benchmarks_text/
│   │   └── imdb/
│   ├── benchmarks_timeseries/
│   │   └── ecg_ptb_xl/
│   ├── benchmarks_vision/
│   │   ├── cifar10/
│   │   └── coco/
│   ├── clinical_audio/
│   ├── clinical_endoscopy/
│   │   ├── kvasir_seg/
│   │   │   ├── SOURCE.yaml
│   │   │   └── raw/
│   │   │       ├── images/cju0qkwjx3ki30801xkit505g.jpg
│   │   │       └── masks/cju0qkwjx3ki30801xkit505g.png
│   │   └── polypgen/
│   ├── clinical_pathology/
│   │   └── blood_cells/
│   ├── clinical_radiology/
│   ├── clinical_tabular/
│   ├── clinical_ultrasound/
│   └── education/
│
├── l2_silver/                                 # Warehouse 2 — Curated Annotations, Masks & Feature Store
│   ├── benchmarks_tabular/
│   │   └── titanic/
│   │       └── clean_features.parquet         # Conformed types, imputed missing values
│   ├── clinical_endoscopy/
│   │   ├── kvasir_seg/
│   │   │   ├── annotations_coco.json          # Conformed labels (COCO bounding boxes & polygons)
│   │   │   ├── masks/                         # Standardized 1-channel binary masks (.png)
│   │   │   ├── embeddings/                    # Precomputed Foundation Model Representations
│   │   │   │   ├── dinov2_vitb14.parquet      # 768-dim patch vectors per image_id
│   │   │   │   └── clip_vit_b32.parquet       # 512-dim visual embeddings
│   │   │   └── curation_report.json           # Data quality audit (dropped corrupt hashes)
│   │   └── polyp_yolo/
│   ├── clinical_pathology/
│   └── features/                              # Global Multimodal Feature Store (.parquet)
│       ├── multimodal_biomarkers.parquet      # Standardized tabular biomarkers/features
│       └── ecg_timeseries_windows.parquet     # Extracted rolling stats & FFT features
│
└── l3_gold/                                   # Warehouse 3 — Model-Ready Training Packages
    ├── benchmarks_tabular/
    │   └── titanic/
    │       ├── train.parquet                  # Direct columnar train split (no tar needed)
    │       ├── val.parquet                    # Direct columnar validation split
    │       └── titanic_v1.manifest.json       # SHA-256 digests and row split counts
    └── clinical_endoscopy/
        ├── 016_polyp_fast_diag_dataset/
        ├── ldpolypvideo_yolo/
        ├── kvasir_seg_v1.tar.gz               # Leak-free train/val/test bundle for Colab NVMe
        └── kvasir_seg_v1.manifest.json        # SHA-256 digest, group-aware split stats
```

---

## 2. Layer Specifications

### `l0_landing/`: Ephemeral Staging
- **Purpose**: Temporary staging buffer for raw uploads and vendor downloads (Kaggle API, PhysioNet, Zenodo).
- **Schema Level (5 schemas)**: `benchmarks_audio`, `benchmarks_vision`, `clinical_endoscopy`, `clinical_ultrasound`, `education`.
- **Zero-Duplication**: Move validated files into `l1_bronze/` rather than copying. Never referenced by training scripts or feature jobs.

### `l1_bronze/`: Immutable Raw Sources
- **Purpose**: Ground-truth raw data preserved exactly as delivered by upstream sources.
- **12 Flat Schemas**:
  - **Clinical (6)**: `clinical_audio`, `clinical_endoscopy`, `clinical_pathology`, `clinical_radiology`, `clinical_tabular`, `clinical_ultrasound`
  - **Education (1)**: `education`
  - **Benchmarks (5)**: `benchmarks_audio`, `benchmarks_tabular`, `benchmarks_text`, `benchmarks_timeseries`, `benchmarks_vision`
- **Provenance (`SOURCE.yaml`)**: Every dataset folder records source metadata:
  ```yaml
  name: kvasir_seg
  category: clinical_endoscopy
  task: semantic_segmentation
  domain: medical
  url: "https://datasets.simula.no/kvasir-seg/"
  license: "CC BY 4.0"
  download_date: "2026-09-07"
  original_checksum: "sha256:abc123..."
  sample_count: 1000
  ```
- **Immutability**: Raw files must never be modified or normalized in-place.

### `l2_silver/`: Curated Annotations, Masks & Feature Store
- **Purpose**: Standardized annotations, conformed masks, and offline precomputed representations.
- **Active Schemas**: `benchmarks_tabular`, `clinical_endoscopy`, `clinical_pathology` (plus `features/` for global tables).
- **No Image Duplication**: Raw images remain referenced from Bronze; Silver only stores conformed annotations and embeddings.
- **Mask Standardization (`masks/*.png`)**: Inconsistent vendor masks (RGB, boolean, polygons) are converted to standardized 1-channel grayscale PNGs (`0` = background, `255` = target).
- **Conformed Annotations (`annotations_coco.json`)**: Bounding boxes and segmentation polygons converted to standard COCO JSON format.
- **Offline Feature Store**: Resides in `l2_silver/features/` or `l2_silver/<schema>/<dataset>/embeddings/` as compressed Apache Parquet (`.parquet`).

### `l3_gold/`: Model-Ready Training Bundles
- **Purpose**: Verified, leak-free training packages optimized for Colab Pro+ GPU execution and Hugging Face Hub distribution.
- **Active Schemas**: `benchmarks_tabular`, `clinical_endoscopy`.
- **Bundle Packaging (`.tar.gz`) for Loose Files**: Multi-file datasets (images, masks, audio) are archived as a single compressed `.tar.gz` containing frozen `train/`, `val/`, and `test/` splits. Prevents FUSE streaming bottlenecks by unpacking to local NVMe SSD before training.
- **Direct Parquet Splits for Tabular & Features**: Saved directly as `train.parquet` and `val.parquet` without tar archives.
- **Companion Manifest (`.manifest.json`)**: Records SHA-256 digest, group-aware split confirmation, split counts, and class distributions.

---

## 3. Dataset Catalog & Lineage Tracking

### `MANIFEST.json` Single Source of Truth
- Located at `ops/MANIFEST.json` (configurable via `resolve_manifest_path()` for `DATA_LAKE_DIR` overrides).
- Managed by [`src/config/manifest.py`](../../src/config/manifest.py).
- Enforces instant catalog lookups (`load_manifest()`) without recursive cloud filesystem scanning.
- Automated update after ingestion: `update_manifest_entry(dataset_name, category, bronze_dir)`.

### MLflow Lineage Logging
Every experiment run automatically logs its data lineage:
```python
from src.data.mlflow_tracker import log_medallion_dataset

log_medallion_dataset(
    archive_path=gold_archive,
    manifest_path=manifest_path,
    dataset_name="kvasir_seg",
    category="clinical_endoscopy",
    version="v1",
)
```
This logs `medallion.tier: l3_gold`, the Gold bundle digest, Bronze origin (`l1_bronze/clinical_endoscopy/kvasir_seg`), and split counts as immutable MLflow run tags.
