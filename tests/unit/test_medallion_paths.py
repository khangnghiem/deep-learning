"""
Unit tests for Option A Lakehouse Medallion paths, manifest management, and MLflow lineage tracking.

Tests cover:
- Option A root warehouses (l0_landing, l1_bronze, l2_silver, l3_gold) at Drive root
- 12 flat snake_case schemas under l1_bronze/
- Legacy fallback (data/, data_lake/, 0_landing..3_gold, 00_landing..03_gold, 01_bronze_<cat>)
- Backward-compatible aliases (DATA == DATA_LAKE, BRONZE_ROOT == BRONZE, CHECKPOINTS == TRAINED)
- Dynamic directory resolution and ops/MANIFEST.json generation/loading
- MLflow dataset lineage tracking (medallion.tier == l3_gold)
"""

import json
from pathlib import Path
import pytest

from src.config import manifest as manifest_mod
from src.config.paths import (
    DATA,
    DATA_LAKE,
    LANDING,
    BRONZE,
    BRONZE_ROOT,
    SILVER,
    GOLD,
    FEATURES,
    FEATURE_STORE,
    CHECKPOINTS,
    TRAINED,
    REGISTRY,
    BRONZE_AUDIO,
    BRONZE_CLINICAL_AUDIO,
    BRONZE_CLINICAL_ENDOSCOPY,
    BRONZE_CLINICAL_PATHOLOGY,
    BRONZE_CLINICAL_RADIOLOGY,
    BRONZE_CLINICAL_TABULAR,
    BRONZE_CLINICAL_ULTRASOUND,
    BRONZE_DETECTION,
    BRONZE_EDUCATION,
    BRONZE_GENERATIVE,
    BRONZE_MEDICAL,
    BRONZE_NLP,
    BRONZE_TABULAR,
    BRONZE_TEXT,
    BRONZE_TIMESERIES,
    BRONZE_VIDEO,
    BRONZE_VISION,
    SILVER_CLINICAL_ENDOSCOPY,
    SILVER_CLINICAL_PATHOLOGY,
    GOLD_CLINICAL_ENDOSCOPY,
    KNOWN_CATEGORIES,
    KNOWN_SCHEMAS,
    get_bronze_path,
    get_all_bronze_paths,
    get_silver_path,
    get_gold_path,
    _resolve_data_root,
    _resolve_dir,
    _resolve_layer,
)
from src.data.gold import _resolve_gold_dir
from src.data.mlflow_tracker import (
    compute_file_sha256,
    create_gold_manifest,
    log_medallion_dataset,
)

EXPECTED_OPTION_A_SCHEMAS = [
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


class TestBackwardCompatibleAliases:
    """Verify backward-compatible and Option A aliases resolve consistently."""

    def test_data_alias_equals_data_lake(self):
        """DATA and DATA_LAKE must resolve to the same path."""
        assert DATA == DATA_LAKE

    def test_bronze_root_equals_bronze(self):
        """BRONZE_ROOT and BRONZE must resolve to the same path."""
        assert BRONZE_ROOT == BRONZE

    def test_checkpoints_alias_equals_trained(self):
        """CHECKPOINTS and TRAINED must resolve to the same path."""
        assert CHECKPOINTS == TRAINED

    def test_feature_store_alias(self):
        """FEATURE_STORE must equal FEATURES and live under SILVER."""
        assert FEATURE_STORE == FEATURES
        assert FEATURES.parent == SILVER

    def test_schema_convenience_constants(self):
        """All 12 Bronze schema constants and Silver/Gold schema shortcuts resolve cleanly."""
        assert BRONZE_CLINICAL_ENDOSCOPY == BRONZE / "clinical_endoscopy"
        assert BRONZE_CLINICAL_ULTRASOUND == BRONZE / "clinical_ultrasound"
        assert BRONZE_CLINICAL_RADIOLOGY == BRONZE / "clinical_radiology"
        assert BRONZE_CLINICAL_PATHOLOGY == BRONZE / "clinical_pathology"
        assert BRONZE_CLINICAL_TABULAR == BRONZE / "clinical_tabular"
        assert BRONZE_CLINICAL_AUDIO == BRONZE / "clinical_audio"
        assert BRONZE_EDUCATION == BRONZE / "education"
        assert BRONZE_VISION == BRONZE / "benchmarks_vision"
        assert BRONZE_AUDIO == BRONZE / "benchmarks_audio"
        assert BRONZE_TEXT == BRONZE / "benchmarks_text"
        assert BRONZE_TABULAR == BRONZE / "benchmarks_tabular"
        assert BRONZE_TIMESERIES == BRONZE / "benchmarks_timeseries"

        assert BRONZE_MEDICAL == BRONZE_CLINICAL_ENDOSCOPY
        assert BRONZE_DETECTION == BRONZE_VISION
        assert BRONZE_GENERATIVE == BRONZE_VISION
        assert BRONZE_NLP == BRONZE_TEXT
        assert BRONZE_VIDEO == BRONZE_CLINICAL_ENDOSCOPY

        assert SILVER_CLINICAL_ENDOSCOPY == SILVER / "clinical_endoscopy"
        assert SILVER_CLINICAL_PATHOLOGY == SILVER / "clinical_pathology"
        assert GOLD_CLINICAL_ENDOSCOPY == GOLD / "clinical_endoscopy"


class TestDynamicResolution:
    """Test _resolve_data_root, _resolve_dir, and _resolve_layer helpers."""

    def test_resolve_dir_prefers_new_name(self, tmp_path):
        """When both 'data' and 'data_lake' exist, prefer 'data'."""
        (tmp_path / "data").mkdir()
        (tmp_path / "data_lake").mkdir()
        assert _resolve_dir(tmp_path, "data", "data_lake") == tmp_path / "data"

    def test_resolve_dir_falls_back_to_legacy(self, tmp_path):
        """When only 'data_lake' exists, use it."""
        (tmp_path / "data_lake").mkdir()
        assert _resolve_dir(tmp_path, "data", "data_lake") == tmp_path / "data_lake"

    def test_resolve_dir_defaults_to_new_name(self, tmp_path):
        """When neither exists, default to new name."""
        assert _resolve_dir(tmp_path, "data", "data_lake") == tmp_path / "data"

    def test_resolve_data_root_prefers_option_a_warehouses(self, tmp_path):
        """When Option A root warehouses exist at Drive root, resolve directly to Drive root."""
        (tmp_path / "l1_bronze").mkdir()
        (tmp_path / "data").mkdir()
        assert _resolve_data_root(tmp_path) == tmp_path

    def test_resolve_data_root_falls_back_to_legacy_wrapper(self, tmp_path):
        """When only legacy data/ or data_lake/ exists, fall back to it."""
        (tmp_path / "data").mkdir()
        assert _resolve_data_root(tmp_path) == tmp_path / "data"

        tmp2 = tmp_path / "drive2"
        tmp2.mkdir()
        (tmp2 / "data_lake").mkdir()
        assert _resolve_data_root(tmp2) == tmp2 / "data_lake"

    def test_resolve_data_root_defaults_to_drive_root(self, tmp_path):
        """Fresh installs with no existing folders default to Option A Drive root."""
        assert _resolve_data_root(tmp_path) == tmp_path

    def test_resolve_layer_prefers_new_prefix(self, tmp_path):
        """When both 'l0_landing' and legacy prefixes exist, prefer 'l0_landing'."""
        (tmp_path / "l0_landing").mkdir()
        (tmp_path / "0_landing").mkdir()
        (tmp_path / "00_landing").mkdir()
        assert _resolve_layer(tmp_path, "l0", "0", "landing", "00") == tmp_path / "l0_landing"

    def test_resolve_layer_four_arg_backward_compatible(self, tmp_path):
        """4-argument _resolve_layer still works cleanly."""
        (tmp_path / "0_landing").mkdir()
        (tmp_path / "00_landing").mkdir()
        assert _resolve_layer(tmp_path, "0", "00", "landing") == tmp_path / "0_landing"

    def test_resolve_layer_falls_back_to_legacy_prefix(self, tmp_path):
        """Falls back from l0_ to 0_ to 00_."""
        (tmp_path / "0_landing").mkdir()
        (tmp_path / "00_landing").mkdir()
        assert _resolve_layer(tmp_path, "l0", "0", "landing", "00") == tmp_path / "0_landing"

        tmp2 = tmp_path / "only_00"
        tmp2.mkdir()
        (tmp2 / "00_landing").mkdir()
        assert _resolve_layer(tmp2, "l0", "0", "landing", "00") == tmp2 / "00_landing"

    def test_resolve_layer_defaults_to_new_prefix(self, tmp_path):
        """When neither exists, default to Option A prefix."""
        assert _resolve_layer(tmp_path, "l0", "0", "landing", "00") == tmp_path / "l0_landing"


class TestMedallionPaths:
    """Test path resolution for Option A schemas and legacy Medallion layers."""

    def test_default_constants(self):
        """Layer names use Option A convention OR legacy fallback depending on disk."""
        assert LANDING.name in ("l0_landing", "0_landing", "00_landing")
        assert BRONZE.name in ("l1_bronze", "1_bronze", "01_bronze")
        assert SILVER.name in ("l2_silver", "2_silver", "02_silver")
        assert GOLD.name in ("l3_gold", "3_gold", "03_gold")
        assert BRONZE_ROOT == BRONZE
        assert FEATURES.name == "features"
        assert FEATURE_STORE == FEATURES
        assert FEATURES.parent == SILVER

    def test_known_schemas(self):
        """All 12 Option A schemas are exposed in KNOWN_SCHEMAS and KNOWN_CATEGORIES."""
        assert sorted(KNOWN_SCHEMAS) == EXPECTED_OPTION_A_SCHEMAS
        assert KNOWN_CATEGORIES == KNOWN_SCHEMAS

    def test_get_bronze_path_option_a_schemas(self, monkeypatch, tmp_path):
        """Option A schemas resolve directly under l1_bronze/<schema>."""
        bronze = tmp_path / "l1_bronze"
        monkeypatch.setattr("src.config.paths.DATA", tmp_path)
        monkeypatch.setattr("src.config.paths.DATA_LAKE", tmp_path)
        monkeypatch.setattr("src.config.paths.BRONZE", bronze)
        monkeypatch.setattr("src.config.paths.BRONZE_ROOT", bronze)

        for schema in ("clinical_endoscopy", "clinical_pathology", "benchmarks_vision", "education"):
            assert get_bronze_path(schema) == bronze / schema

    def test_get_bronze_path_hierarchical(self, monkeypatch, tmp_path):
        """When l1_bronze/<schema> exists, it should be preferred over legacy flat folders."""
        bronze_endoscopy = tmp_path / "l1_bronze" / "clinical_endoscopy"
        bronze_endoscopy.mkdir(parents=True)

        legacy_medical = tmp_path / "01_bronze_medical"
        legacy_medical.mkdir(parents=True)

        monkeypatch.setattr("src.config.paths.DATA", tmp_path)
        monkeypatch.setattr("src.config.paths.DATA_LAKE", tmp_path)
        monkeypatch.setattr("src.config.paths.BRONZE", tmp_path / "l1_bronze")

        resolved = get_bronze_path("medical")
        assert resolved == bronze_endoscopy

    def test_get_bronze_path_legacy_aliases(self, monkeypatch, tmp_path):
        """Legacy category names remap to Option A schemas."""
        bronze = tmp_path / "l1_bronze"
        monkeypatch.setattr("src.config.paths.DATA", tmp_path)
        monkeypatch.setattr("src.config.paths.DATA_LAKE", tmp_path)
        monkeypatch.setattr("src.config.paths.BRONZE", bronze)

        expected = {
            "medical": "clinical_endoscopy",
            "video": "clinical_endoscopy",
            "endoscopy": "clinical_endoscopy",
            "ultrasound": "clinical_ultrasound",
            "radiology": "clinical_radiology",
            "pathology": "clinical_pathology",
            "vision": "benchmarks_vision",
            "detection": "benchmarks_vision",
            "generative": "benchmarks_vision",
            "audio": "benchmarks_audio",
            "text": "benchmarks_text",
            "nlp": "benchmarks_text",
            "tabular": "benchmarks_tabular",
            "timeseries": "benchmarks_timeseries",
            "education": "education",
        }
        for legacy_cat, schema in expected.items():
            assert get_bronze_path(legacy_cat) == bronze / schema

    def test_get_bronze_path_legacy_fallback(self, monkeypatch, tmp_path):
        """When l1_bronze/<schema> does not exist but 01_bronze_<category> does, fall back."""
        data = tmp_path / "data"
        legacy_vision = data / "01_bronze_vision"
        legacy_vision.mkdir(parents=True)

        monkeypatch.setattr("src.config.paths.DATA", data)
        monkeypatch.setattr("src.config.paths.DATA_LAKE", data)
        monkeypatch.setattr("src.config.paths.BRONZE", data / "1_bronze")

        resolved = get_bronze_path("vision")
        assert resolved == legacy_vision

    def test_get_bronze_path_new_flat_legacy(self, monkeypatch, tmp_path):
        """When only '1_bronze_<category>' flat pattern exists, it should be found."""
        data = tmp_path / "data"
        flat_audio = data / "1_bronze_audio"
        flat_audio.mkdir(parents=True)

        monkeypatch.setattr("src.config.paths.DATA", data)
        monkeypatch.setattr("src.config.paths.DATA_LAKE", data)
        monkeypatch.setattr("src.config.paths.BRONZE", data / "1_bronze")

        resolved = get_bronze_path("audio")
        assert resolved == flat_audio

    def test_get_silver_and_gold_paths(self, monkeypatch, tmp_path):
        silver_end = tmp_path / "l2_silver" / "clinical_endoscopy"
        silver_end.mkdir(parents=True)
        gold_end = tmp_path / "l3_gold" / "clinical_endoscopy"
        gold_end.mkdir(parents=True)

        monkeypatch.setattr("src.config.paths.SILVER", tmp_path / "l2_silver")
        monkeypatch.setattr("src.config.paths.GOLD", tmp_path / "l3_gold")

        assert get_silver_path("clinical_endoscopy") == silver_end
        assert get_silver_path() == tmp_path / "l2_silver"
        assert get_gold_path("clinical_endoscopy") == gold_end
        assert get_gold_path() == tmp_path / "l3_gold"

    def test_get_all_bronze_paths_option_a(self, monkeypatch, tmp_path):
        bronze = tmp_path / "l1_bronze"
        for cat in ["benchmarks_audio", "benchmarks_vision", "clinical_endoscopy"]:
            (bronze / cat).mkdir(parents=True)

        monkeypatch.setattr("src.config.paths.DATA", tmp_path)
        monkeypatch.setattr("src.config.paths.DATA_LAKE", tmp_path)
        monkeypatch.setattr("src.config.paths.BRONZE", bronze)

        paths = get_all_bronze_paths()
        assert sorted([p.name for p in paths]) == [
            "benchmarks_audio",
            "benchmarks_vision",
            "clinical_endoscopy",
        ]

    def test_get_all_bronze_paths_defaults_to_12_schemas(self, monkeypatch, tmp_path):
        bronze = tmp_path / "l1_bronze"
        monkeypatch.setattr("src.config.paths.DATA", tmp_path)
        monkeypatch.setattr("src.config.paths.DATA_LAKE", tmp_path)
        monkeypatch.setattr("src.config.paths.BRONZE", bronze)

        paths = get_all_bronze_paths()
        assert sorted([p.name for p in paths]) == EXPECTED_OPTION_A_SCHEMAS


class TestManifestOptionA:
    """Test ops/MANIFEST.json resolution, generation, incremental update, and loading."""

    def test_resolve_manifest_path_option_a_vs_override(self, tmp_path):
        drive = tmp_path
        ops = drive / "ops"
        data_sub = drive / "custom_lake"

        assert manifest_mod.resolve_manifest_path(drive, drive, ops) == ops / "MANIFEST.json"
        assert manifest_mod.resolve_manifest_path(data_sub, drive, ops) == data_sub / "MANIFEST.json"

    def test_generate_update_and_load_manifest(self, monkeypatch, tmp_path):
        kvasir_dir = tmp_path / "l1_bronze" / "clinical_endoscopy" / "kvasir_seg"
        cifar_dir = tmp_path / "l1_bronze" / "benchmarks_vision" / "cifar10"
        kvasir_dir.mkdir(parents=True)
        cifar_dir.mkdir(parents=True)
        (kvasir_dir / "img.jpg").write_bytes(b"abc")
        (cifar_dir / "batch.bin").write_bytes(b"123456")

        manifest_file = tmp_path / "ops" / "MANIFEST.json"
        monkeypatch.setattr(manifest_mod, "DATA_LAKE", tmp_path)
        monkeypatch.setattr(manifest_mod, "MANIFEST_PATH", manifest_file)
        monkeypatch.setattr(
            manifest_mod,
            "get_all_bronze_paths",
            lambda: [kvasir_dir.parent, cifar_dir.parent],
        )

        generated = manifest_mod.generate_manifest()
        assert manifest_file.exists()
        assert generated["summary"]["total_datasets"] == 2
        assert generated["datasets"]["kvasir_seg"]["path"] == "l1_bronze/clinical_endoscopy/kvasir_seg"
        assert "l1_bronze/clinical_endoscopy" in generated["layers"]

        # Incremental update adds a new dataset
        esc_dir = tmp_path / "l1_bronze" / "benchmarks_audio" / "esc50"
        esc_dir.mkdir(parents=True)
        (esc_dir / "sound.wav").write_bytes(b"wav")
        manifest_mod.update_manifest_entry("esc50", "benchmarks_audio", esc_dir)

        loaded = manifest_mod.load_manifest(max_age_hours=24)
        assert loaded["summary"]["total_datasets"] == 3
        assert loaded["datasets"]["esc50"]["path"] == "l1_bronze/benchmarks_audio/esc50"
        assert "l1_bronze/benchmarks_audio" in loaded["layers"]


class TestGoldResolution:
    """Test dataset resolution in Gold layer across hierarchical and flat layouts."""

    def test_resolve_flat_dataset(self, monkeypatch, tmp_path):
        gold = tmp_path / "l3_gold"
        ds_train = gold / "my_dataset" / "train"
        ds_train.mkdir(parents=True)

        monkeypatch.setattr("src.data.gold.GOLD", gold)

        resolved = _resolve_gold_dir("my_dataset", "train")
        assert resolved == ds_train

    def test_resolve_hierarchical_dataset(self, monkeypatch, tmp_path):
        gold = tmp_path / "l3_gold"
        ds_train = gold / "clinical_endoscopy" / "kvasir_seg" / "train"
        ds_train.mkdir(parents=True)

        monkeypatch.setattr("src.data.gold.GOLD", gold)

        resolved = _resolve_gold_dir("kvasir_seg", "train", category="clinical_endoscopy")
        assert resolved == ds_train

        resolved_auto = _resolve_gold_dir("kvasir_seg", "train")
        assert resolved_auto == ds_train


class TestMLflowTracker:
    """Test SHA-256 calculation, manifest generation, and MLflow dataset lineage logging."""

    def test_compute_file_sha256(self, tmp_path):
        dummy_file = tmp_path / "test.txt"
        dummy_file.write_text("deep learning medallion test")

        sha256 = compute_file_sha256(dummy_file)
        assert isinstance(sha256, str)
        assert len(sha256) == 64

    def test_create_gold_manifest(self, tmp_path):
        archive = tmp_path / "kvasir_seg_v1.tar.gz"
        archive.write_bytes(b"dummy archive content")

        manifest_path = create_gold_manifest(
            archive_path=archive,
            dataset_name="kvasir_seg",
            category="clinical_endoscopy",
            version="v1",
            split_strategy="group_aware_70_15_15",
            splits={"train": 800, "val": 100, "test": 100},
            source_bronze="l1_bronze/clinical_endoscopy/kvasir_seg",
            curation_recipe="scripts/data/curate_kvasir.py@commit_abc",
        )

        assert manifest_path.exists()
        with open(manifest_path) as f:
            data = json.load(f)

        assert data["dataset_name"] == "kvasir_seg"
        assert data["category"] == "clinical_endoscopy"
        assert data["version"] == "v1"
        assert data["split_strategy"] == "group_aware_70_15_15"
        assert data["splits"]["train"] == 800
        assert len(data["sha256"]) == 64

    def test_log_medallion_dataset_in_mlflow_run(self, tmp_path):
        import mlflow

        archive = tmp_path / "kvasir_seg_v1.tar.gz"
        archive.write_bytes(b"dummy archive content")
        manifest_path = create_gold_manifest(
            archive_path=archive,
            dataset_name="kvasir_seg",
            category="clinical_endoscopy",
            version="v1",
            splits={"train": 800, "val": 100},
        )

        mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
        with mlflow.start_run():
            tags = log_medallion_dataset(
                archive_path=archive,
                manifest_path=manifest_path,
                context="training",
            )
            assert tags["medallion.tier"] == "l3_gold"
            assert tags["medallion.dataset"] == "kvasir_seg"
            assert tags["medallion.category"] == "clinical_endoscopy"
            assert tags["data.samples_train"] == "800"
