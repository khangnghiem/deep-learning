---
id: ADR-0003
status: accepted
date: 2026-12-04
decision-makers: [khangnghiem]
supersedes: [ADR-0001, ADR-0002]
---

# 0003 — Promote Root Medallion Warehouses (`l0_landing`..`l3_gold`) for Lakekeeper & RustFS Alignment

## Context

Under [`ADR-0001`](ADR-0001-medallion-data-lake-architecture.md) and [`ADR-0002`](ADR-0002-google-drive-three-pillar-layout.md), datasets lived beneath `My Drive/data/{0_landing,1_bronze,2_silver,3_gold}/`, while `data/l0_landing/` accumulated deeply nested source folders and empty placeholders.

Looking ahead to an **Apache Iceberg + Lakekeeper + RustFS** Lakehouse, Lakekeeper models storage strictly in **3 layers**:

```text
Warehouse (l0_landing | l1_bronze | l2_silver | l3_gold) > Schema > Table/Dataset
```

Keeping a top-level `data/` wrapper added an extra unnecessary hierarchy level, and nesting raw sources more than 3 levels deep inside `l0_landing/` hindered direct 1:1 mapping to future Object Store prefixes and Iceberg schemas.

## Decision

Adopt **Option A (Root-Level Medallion Warehouses)**:

1. **Promote the 4 Medallion Warehouses Directly to Google Drive Root & Remove `data/`**:
   - `l0_landing/` (5 active schemas; preserves external collaborator folders `shared/` and `shared_thinh/` inside `clinical_endoscopy/`)
   - `l1_bronze/` (12 flat domain-plus-modality schemas across 142 datasets)
   - `l2_silver/` (3 schemas + offline Feature Store at `l2_silver/features/`)
   - `l3_gold/` (2 schemas for training-ready bundles and YOLO/dataset staging)
   - Keep `models/` lifecycle-first (`checkpoints/`, `pretrained/`, `registry/`), `ops/` (`mlflow/mlflow.db` + `MANIFEST.json`), `repos/`, `courses/`, `Colab Notebooks/`, and `archive/` at root (10 visible + 3 hidden = 13 root folders, zero loose root files).
2. **Strict 3-Layer `Warehouse > Schema > Dataset` Topology (`snake_case`)**:
   - Replace nested modal/domain subtrees with **12 flat schemas** under `l1_bronze/`:
     - Clinical: `clinical_audio`, `clinical_endoscopy`, `clinical_pathology`, `clinical_radiology`, `clinical_tabular`, `clinical_ultrasound`
     - Education: `education`
     - Benchmarks: `benchmarks_audio`, `benchmarks_tabular`, `benchmarks_text`, `benchmarks_timeseries`, `benchmarks_vision`
   - Flatten single-child wrappers and remove OS/temp clutter (`__MACOSX`).
3. **Relocate `MANIFEST.json` to `ops/MANIFEST.json`**:
   - Removing `data/` leaves no wrapper folder to hold `MANIFEST.json` without violating the zero-loose-root-files rule. Placing it at `ops/MANIFEST.json` keeps Google Drive root clean while remaining configurable via `resolve_manifest_path()` for legacy `DATA_LAKE_DIR` overrides.
4. **Backward-Compatible Resolution**:
   - [`src/config/paths.py`](../../src/config/paths.py) prefers Option A root warehouses (`l0_landing`..`l3_gold`) and 12 flat schemas while preserving fallback resolution to legacy `data/` / `data_lake/`, `0_` / `00_` layer prefixes, and `BRONZE_MEDICAL` / `BRONZE_NLP` / `BRONZE_DETECTION` aliases.

## Consequences

- **1:1 Lakekeeper/RustFS Readiness**: Every Google Drive path (`<warehouse>/<schema>/<dataset>/`) maps cleanly to `s3://<warehouse>/<schema>/<table>/`.
- **Clean Hierarchy**: Eliminates the redundant `data/` root wrapper and multi-level landing trees.
- **Backward Compatibility**: Legacy consumers importing `BRONZE_MEDICAL`, `BRONZE_NLP`, `get_bronze_path("vision")`, etc., continue to resolve without breaking.
- **Trade-off**: Top-level Drive root holds 4 warehouse folders instead of 1 `data/` folder (10 visible root directories total).
