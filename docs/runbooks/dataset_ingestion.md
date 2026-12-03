# Medallion Dataset Ingestion Runbook

> Step-by-step protocol for downloading, validating, curating, and packaging datasets into the Option A Medallion Lakehouse (`Warehouse > Schema > Dataset`).

---

## 1. Lifecycle Overview

```text
[External Source] (Kaggle / PhysioNet / Zenodo)
       │
       ▼ (Download via API / CLI)
[l0_landing/<schema>/] (Ephemeral staging buffer)
       │
       ▼ (Extract & Validate Checksum)
[l1_bronze/<schema>/<dataset>/] (Immutable Raw Source + SOURCE.yaml)
       │
       ▼ (Update Catalog)
[ops/MANIFEST.json]
       │
       ▼ (Clean Annotations, Generate Masks & Feature Store Embeddings)
[l2_silver/<schema>/<dataset>/]
       │
       ▼ (Create Leak-Free Splits & Bundle)
[l3_gold/<schema>/<dataset>_v1.tar.gz] + [.manifest.json]
```

---

## 2. Ingestion Steps

### Step 1: Download to Staging (`l0_landing/`)
Using dataset ingestion utilities in `scripts/batch_download.py`:
```bash
# Example: Kaggle dataset download
kaggle datasets download -d <owner>/<dataset> -p "/content/drive/MyDrive/l0_landing/clinical_endoscopy/"
```

### Step 2: Register in Immutable Raw Bronze (`l1_bronze/`)
Extract unmodified source files to the appropriate schema namespace:
```bash
mkdir -p "/content/drive/MyDrive/l1_bronze/clinical_endoscopy/kvasir_seg/raw"
unzip "/content/drive/MyDrive/l0_landing/clinical_endoscopy/kvasir-seg.zip" \
  -d "/content/drive/MyDrive/l1_bronze/clinical_endoscopy/kvasir_seg/raw"
```

Create `SOURCE.yaml` in the dataset root:
```yaml
name: kvasir_seg
category: clinical_endoscopy
source_url: https://datasets.simula.no/kvasir-seg/
license: CC BY 4.0
access_date: "2026-09-07"
format: png
modality: endoscopy
original_checksum_sha256: 3a4b...
```

Clean up the staging archive from `l0_landing/`.

### Step 3: Update `MANIFEST.json` Catalog
Update the catalog manifest (`ops/MANIFEST.json`) without scanning the whole drive:
```python
from pathlib import Path
from src.config.manifest import update_manifest_entry

bronze_dir = Path("/content/drive/MyDrive/l1_bronze/clinical_endoscopy/kvasir_seg")
update_manifest_entry(
    dataset_name="kvasir_seg",
    category="clinical_endoscopy",
    bronze_dir=bronze_dir,
)
```

### Step 4: Curate in Silver (`l2_silver/`)
- Convert bounding boxes / polygons to conformed COCO/YOLO JSON (`annotations_coco.json`).
- Standardize segmentation mask values (e.g. `0` = background, `1` = polyp).
- Extract offline high-dimensional representations to `l2_silver/features/` or `embeddings/`.

### Step 5: Package Model-Ready Gold Bundle (`l3_gold/`)
1. Partition dataset strictly by group / subject / scene ID to prevent cross-split data leakage.
2. Structure directory with `train/`, `val/`, `test/`.
3. Create single compressed archive:
   ```bash
   tar -czf "/content/drive/MyDrive/l3_gold/clinical_endoscopy/kvasir_seg_v1.tar.gz" -C /content/kvasir_seg_splits .
   ```
4. Generate companion manifest with SHA-256 digest:
   ```python
   from pathlib import Path
   from src.data.mlflow_tracker import create_gold_manifest

   create_gold_manifest(
       archive_path=Path("/content/drive/MyDrive/l3_gold/clinical_endoscopy/kvasir_seg_v1.tar.gz"),
       dataset_name="kvasir_seg",
       version="v1",
       splits={"train": 800, "val": 100, "test": 100},
       category="clinical_endoscopy",
   )
   ```
