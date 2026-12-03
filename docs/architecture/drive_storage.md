# Google Drive Cloud Storage & 3-Pillar Architecture

> Authoritative specification for Google Drive directory organization, 3-Pillar topology, centralized archive hygiene, and FUSE mount behavior.

---

## 1. Top-Level Root Organization

Google Drive (`khangnghiem@gmail.com`) enforces a strict root-level policy with **zero loose files** and **10 visible root directories** (plus 3 hidden tooling directories) organized by **Option A root-level Medallion warehouses** and core operational pillars:

```text
My Drive/
├── l0_landing/            # WAREHOUSE 0 — Ephemeral raw uploads & staging (5 schemas)
├── l1_bronze/             # WAREHOUSE 1 — Immutable raw sources (12 flat schemas)
├── l2_silver/             # WAREHOUSE 2 — Curated annotations, masks & Feature Store
├── l3_gold/               # WAREHOUSE 3 — Model-ready training bundles & splits
├── models/                # PILLAR 2 — Model Assets (checkpoints, pretrained, registry)
├── ops/                   # PILLAR 3 — MLOps, mlflow/mlflow.db & MANIFEST.json
├── repos/                 # Cloned Git repositories for Colab execution
├── courses/               # Learning materials & coursework
├── Colab Notebooks/       # Colab auto-save directory
└── archive/               # CENTRALIZED ARCHIVE (all legacy & inactive assets)
```

Hidden system directories (`.agents/`, `.secrets/`, `.vscode/`) are permitted for tooling configuration.

---

## 2. Pillar Decomposition (With Concrete Nested Files)

### Pillar 1: Root Medallion Warehouses (`l0_landing/` .. `l3_gold/`)
The authoritative 3-layer (`Warehouse > Schema > Dataset`, `snake_case`) data lake topology with `ops/MANIFEST.json` as the catalog index:

```text
My Drive/
├── ops/MANIFEST.json                          # Single source of truth catalog (SHA-256, paths, counts)
│
├── l0_landing/                                # Warehouse 0 — Ephemeral staging (5 schemas)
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
│   ├── benchmarks_tabular/
│   │   └── titanic/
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
│   ├── clinical_endoscopy/
│   │   ├── kvasir_seg/
│   │   │   ├── annotations_coco.json          # Conformed COCO bounding boxes & polygons
│   │   │   ├── masks/                         # Standardized 1-channel binary masks (.png)
│   │   │   └── embeddings/                    # Precomputed Foundation Model Representations
│   │   └── polyp_yolo/
│   ├── clinical_pathology/
│   └── features/                              # Global Multimodal Feature Store (.parquet)
│
└── l3_gold/                                   # Warehouse 3 — Model-Ready Training Packages
    ├── benchmarks_tabular/
    │   └── titanic/
    │       ├── train.parquet                  # Direct columnar train split
    │       └── val.parquet                    # Direct columnar validation split
    └── clinical_endoscopy/
        ├── 016_polyp_fast_diag_dataset/
        ├── ldpolypvideo_yolo/
        ├── kvasir_seg_v1.tar.gz               # Leak-free train/val/test bundle for Colab NVMe
        └── kvasir_seg_v1.manifest.json        # SHA-256 digest, group-aware split stats
```

---

### Pillar 2: `models/` — Model Lifecycle Assets

Organized strictly by lifecycle phase (**no domain nesting**; application domain is tracked in MLflow metadata):

- `checkpoints/`: 1:1 mapping with `experiments/{NNN}_{dataset}_{model}/`.
- `pretrained/`: Shared foundation backbones (DINOv2, SAM2, ResNet) reused across domains.
- `registry/`: Versioned production inference artifacts (TorchScript, ONNX, TensorRT).

```text
My Drive/models/
├── checkpoints/                               # Active Training Checkpoints by Experiment (1:1 with experiments/)
│   ├── 001_cifar10_cnn/
│   │   ├── best.pt                            # Best validation metric checkpoint
│   │   ├── last.pt                            # Resumption checkpoint for Colab preemption
│   │   ├── config.yaml                        # Frozen hyperparameters
│   │   └── metrics.json                       # Final epoch metrics summary
│   └── 011_polyp_segmentation/
│       ├── best.pt                            # High-performing U-Net / SAM2 adapter weights
│       ├── last.pt
│       └── config.yaml
│
├── pretrained/                                # Foundation Weights Cache (Cross-Session & Cross-Domain)
│   ├── dinov2/
│   │   └── dinov2_vitb14_pretrain.pth         # 350MB DINOv2 vision backbone
│   ├── resnet/
│   │   └── resnet50-11ad3456.pth              # PyTorch official ImageNet weights
│   ├── sam2/
│   │   └── sam2_hiera_large.pt                # SAM2 foundation checkpoint (800MB)
│   └── yolo/
│       └── yolov8x-seg.pt                     # Pretrained YOLO segmentation weights
│
└── registry/                                  # Production-Ready Exported Models
    ├── cifar10_cnn_v1.torchscript.pt          # JIT-compiled TorchScript graph
    ├── kvasir_unet_v1.onnx                    # Exported ONNX graph with dynamic axes
    └── polyp_sam2_trt.engine                  # TensorRT optimized inference engine
```

---

### Pillar 3: `ops/` — MLOps & Tracking
Authoritative storage for persistent experiment tracking, catalog manifest, parameters, and metrics:

```text
My Drive/ops/
├── MANIFEST.json                              # Data Lake catalog index (142 Bronze datasets)
└── mlflow/                                    # Persistent MLflow Central Store
    ├── mlflow.db                              # SQLite tracking database (runs, params, tags)
    └── mlruns/                                # MLflow artifacts storage
        ├── 0/                                 # Default experiment ID
        │   └── meta.yaml
        └── 1/                                 # Dedicated project experiment ID
            ├── <run_id_hash>/
            │   ├── artifacts/                 # Saved confusion matrices, ROC curves, configs
            │   ├── metrics/                   # Epoch loss, Dice, mIoU logs
            │   ├── params/                    # Learning rate, batch size, optimizer
            │   └── tags/                      # Medallion SHA-256 lineage tags
            └── meta.yaml
```

---

## 3. Centralized `archive/` Organization

All inactive, legacy, and non-production materials are consolidated under a single `archive/` root directory:

```text
My Drive/archive/
├── academic/                                  # University materials and coursework
│   └── hcmus/
│       ├── assignments/
│       └── thesis_drafts/
├── docs/                                      # Deprecated project specs and certificates
│   ├── fast_diag_specs_2025/
│   └── certificates/
├── ops/                                       # Deprecated tracking dumps & legacy runs
│   └── mlruns_legacy_2025/
├── personal_office/                           # Standalone Google Workspace documents
│   ├── gdocs/                                 # Old .gdoc narrative reports
│   ├── gsheet/                                # Old .gsheet budget and inventory tables
│   └── gslides/                               # Old presentation slide decks
├── 01_silver/                                 # Retired Silver datasets from pre-v1 era
├── schemas/                                   # Deprecated SQL/NoSQL schemas
└── scripts/                                   # Deprecated standalone ingestion scripts
```

**Retention Rule**: When retiring experiments, datasets, or documentation, never leave orphan folders in root or in warehouse folders. Move them into the appropriate `archive/` category.

---

## 4. Environment Path Resolution Matrix

All repository code accesses these Google Drive paths dynamically via [`src.config.paths`](../../src/config/paths.py):

| Logical Variable | Local macOS Path (`khangnghiem`) | Google Colab Pro+ Headless Path |
| :--- | :--- | :--- |
| `DRIVE` | `~/Library/CloudStorage/GoogleDrive-khangnghiem@gmail.com/My Drive` | `/content/drive/MyDrive` |
| `DATA` (`DATA_LAKE`) | `.../My Drive` (Option A root) | `/content/drive/MyDrive` (Option A root) |
| `LANDING` | `.../My Drive/l0_landing` | `/content/drive/MyDrive/l0_landing` |
| `BRONZE` (`BRONZE_ROOT`) | `.../My Drive/l1_bronze` | `/content/drive/MyDrive/l1_bronze` |
| `SILVER` | `.../My Drive/l2_silver` | `/content/drive/MyDrive/l2_silver` |
| `FEATURE_STORE` | `.../My Drive/l2_silver/features` | `/content/drive/MyDrive/l2_silver/features` |
| `GOLD` | `.../My Drive/l3_gold` | `/content/drive/MyDrive/l3_gold` |
| `MANIFEST_PATH` | `.../My Drive/ops/MANIFEST.json` | `/content/drive/MyDrive/ops/MANIFEST.json` |
| `CHECKPOINTS` | `.../My Drive/models/checkpoints` | `/content/drive/MyDrive/models/checkpoints` |
| `PRETRAINED` | `.../My Drive/models/pretrained` | `/content/drive/MyDrive/models/pretrained` |
| `MLFLOW_TRACKING_URI` | `sqlite:///.../My Drive/ops/mlflow/mlflow.db` | `sqlite:////content/drive/MyDrive/ops/mlflow/mlflow.db` |

---

## 5. Google Drive FUSE Mount Rules & Gotchas

On local macOS machines (`~/Library/CloudStorage/GoogleDrive-...`) and Google Colab (`/content/drive/MyDrive`):

1. **Never Perform Recursive Directory Scans on FUSE**:
   Calling `os.walk()` or `Path.rglob()` on large Drive folders (e.g. Bronze or Checkpoints with >50,000 files) causes FUSE to hang indefinitely due to high API round-trip latency. Always read from `ops/MANIFEST.json` or query specific known dataset paths.
2. **FileProvider Asynchronous Reparenting**:
   On macOS FileProvider, directory renames executed via low-level POSIX commands (`os.rename()`) on cloud-only folders can be delayed in syncing upstream. For cloud-wide structural reorganizations, use the Google Drive Web UI or Drive API.
3. **Multi-Account Verification**:
   Ensure browser profiles and local mounts are authenticated to the primary production account (`khangnghiem@gmail.com`), not secondary test accounts.
