"""
Data Lake MANIFEST.json management.

Enforces MANIFEST.json as the single source of truth for data lake contents.
The manifest must be kept fresh — scanning code reads from it instead of
crawling 220K+ files on disk.

Usage:
    from src.config.manifest import load_manifest, generate_manifest

    # Load (raises StaleManifestError if too old)
    manifest = load_manifest(max_age_hours=24)

    # Regenerate after ingestion
    manifest = generate_manifest()
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from src.config.paths import DATA_LAKE, DRIVE, OPS, get_all_bronze_paths


# =============================================================================
# Constants & Resolution
# =============================================================================


def resolve_manifest_path(
    data_root: Path = DATA_LAKE,
    drive_root: Path = DRIVE,
    ops_dir: Path = OPS,
) -> Path:
    """Resolve MANIFEST.json location without leaving loose files in Drive root."""
    if data_root == drive_root:
        return ops_dir / "MANIFEST.json"
    return data_root / "MANIFEST.json"


MANIFEST_PATH = resolve_manifest_path()


# =============================================================================
# Exceptions
# =============================================================================


class StaleManifestError(Exception):
    """Raised when MANIFEST.json is older than the allowed threshold."""

    pass


# =============================================================================
# Internal Helpers
# =============================================================================


def _scan_dataset_stats(ds_dir: Path, category: str, data_root: Path) -> tuple[dict, int, int, int]:
    """Collect file/dir counts, size, and extensions for a single bronze dataset."""
    files = list(ds_dir.rglob("*"))
    file_list = [f for f in files if f.is_file()]
    file_count = len(file_list)
    dir_count = sum(1 for f in files if f.is_dir())

    try:
        size_bytes = sum(f.stat().st_size for f in file_list)
    except OSError:
        size_bytes = 0

    extensions = {f.suffix.lower() for f in file_list[:100] if f.suffix}
    try:
        rel_path = str(ds_dir.relative_to(data_root))
    except ValueError:
        rel_path = ds_dir.name

    info = {
        "category": category,
        "path": rel_path,
        "file_count": file_count,
        "dir_count": dir_count,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "empty": file_count == 0,
        "extensions": sorted(extensions),
    }
    return info, file_count, size_bytes, dir_count


def _extract_bronze_category(bronze_dir: Path) -> str:
    """Derive schema/category name from either Option A schema dir or legacy flat dir."""
    name = bronze_dir.name
    for prefix in ("01_bronze_", "1_bronze_"):
        if name.startswith(prefix):
            return name[len(prefix):]
    if name in ("01_bronze", "1_bronze", "l1_bronze"):
        return "legacy"
    return name


def _compute_layer_key(bronze_dir: Path, data_root: Path) -> str:
    """Compute relative layer key (e.g. 'l1_bronze/clinical_endoscopy')."""
    try:
        return str(bronze_dir.relative_to(data_root))
    except ValueError:
        return bronze_dir.name


# =============================================================================
# Core Functions
# =============================================================================


def load_manifest(max_age_hours: int = 24) -> dict:
    """Load MANIFEST.json, enforcing freshness."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"MANIFEST.json not found at {MANIFEST_PATH}. "
            "Run generate_manifest() from Colab to create it."
        )

    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)

    if max_age_hours > 0:
        generated_at = manifest.get("generated_at", "")
        if generated_at:
            try:
                gen_time = datetime.fromisoformat(generated_at)
                if gen_time.tzinfo is None:
                    gen_time = gen_time.replace(tzinfo=timezone.utc)
                age_hours = (datetime.now(timezone.utc) - gen_time).total_seconds() / 3600
                if age_hours > max_age_hours:
                    raise StaleManifestError(
                        f"MANIFEST.json is {age_hours:.1f}h old "
                        f"(max: {max_age_hours}h). "
                        "Run generate_manifest() to refresh."
                    )
            except (ValueError, TypeError):
                pass

    return manifest


def generate_manifest() -> dict:
    """Scan all bronze schema directories and write a fresh MANIFEST.json."""
    print("=== Generating MANIFEST.json ===")

    manifest = {
        "generated_at": datetime.now().isoformat(),
        "data_lake_path": str(DATA_LAKE),
        "layers": {},
        "datasets": {},
        "summary": {},
    }

    bronze_categories = [p for p in get_all_bronze_paths() if p.exists()]
    total_datasets = 0
    total_files = 0
    total_size_bytes = 0

    for bronze_dir in bronze_categories:
        category = _extract_bronze_category(bronze_dir)
        category_datasets = []

        for ds_dir in sorted(bronze_dir.iterdir()):
            if not ds_dir.is_dir():
                continue
            ds_info, file_count, size_bytes, _ = _scan_dataset_stats(
                ds_dir, category, DATA_LAKE
            )
            manifest["datasets"][ds_dir.name] = ds_info
            category_datasets.append(ds_dir.name)
            total_datasets += 1
            total_files += file_count
            total_size_bytes += size_bytes

        layer_key = _compute_layer_key(bronze_dir, DATA_LAKE)
        manifest["layers"][layer_key] = {
            "dataset_count": len(category_datasets),
            "datasets": category_datasets,
        }
        print(f"  {layer_key}: {len(category_datasets)} datasets")

    manifest["summary"] = {
        "total_datasets": total_datasets,
        "total_files": total_files,
        "total_size_gb": round(total_size_bytes / (1024**3), 2),
        "categories": len(bronze_categories),
        "empty_datasets": sum(1 for d in manifest["datasets"].values() if d["empty"]),
    }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n✅ MANIFEST.json written to {MANIFEST_PATH}")
    return manifest


def update_manifest_entry(dataset_name: str, category: str, bronze_dir: Path) -> None:
    """Update a single dataset entry in MANIFEST.json after download."""
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r") as f:
            manifest = json.load(f)
    else:
        manifest = {
            "generated_at": datetime.now().isoformat(),
            "data_lake_path": str(DATA_LAKE),
            "layers": {},
            "datasets": {},
            "summary": {},
        }

    if not bronze_dir.exists():
        return

    ds_info, _, _, _ = _scan_dataset_stats(bronze_dir, category, DATA_LAKE)
    manifest["datasets"][dataset_name] = ds_info

    layer_name = _compute_layer_key(bronze_dir.parent, DATA_LAKE)
    if layer_name not in manifest.get("layers", {}):
        manifest["layers"][layer_name] = {"dataset_count": 0, "datasets": []}

    layer = manifest["layers"][layer_name]
    if dataset_name not in layer["datasets"]:
        layer["datasets"].append(dataset_name)
        layer["datasets"].sort()
        layer["dataset_count"] = len(layer["datasets"])

    manifest["generated_at"] = datetime.now().isoformat()

    all_datasets = manifest.get("datasets", {})
    manifest["summary"] = {
        "total_datasets": len(all_datasets),
        "total_files": sum(d.get("file_count", 0) for d in all_datasets.values()),
        "total_size_gb": round(
            sum(d.get("size_mb", 0) for d in all_datasets.values()) / 1024, 2
        ),
        "categories": len(manifest.get("layers", {})),
        "empty_datasets": sum(1 for d in all_datasets.values() if d.get("empty")),
    }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"📋 MANIFEST.json updated: {dataset_name} "
        f"({ds_info['file_count']} files, {ds_info['size_mb']:.1f} MB)"
    )


def get_manifest_datasets() -> set:
    """Return set of all dataset names from MANIFEST.json."""
    manifest = load_manifest()
    return set(manifest.get("datasets", {}).keys())
