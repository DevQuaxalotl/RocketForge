import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import import_legacy_build as importer
import pytest


def make_legacy_build(models_root):
    build_root = models_root / "V1"
    checkpoint = build_root / "legacy_import" / "Training Stages" / "Warmup" / "v1.00" / "1000"
    checkpoint.mkdir(parents=True)
    (checkpoint / "POLICY.lt").write_text("policy", encoding="utf-8")
    return build_root


def files_under(root):
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


def test_imports_into_a_new_build(tmp_path):
    build_root = make_legacy_build(tmp_path / "Models")

    importer.import_legacy_build(build_root, dry_run=False)

    segment_root = build_root / "segments" / "v1.00_Warmup"
    segment = json.loads((segment_root / "segment.json").read_text(encoding="utf-8"))
    assert segment["end_timestep"] == 1000
    assert (segment_root / "checkpoints" / "1000" / "POLICY.lt").exists()


@pytest.mark.parametrize("existing", ["save_format.json", "V1/build.json", "V1/segments/v1.00_Warmup/segment.json"])
def test_refuses_converted_and_existing_builds(tmp_path, existing):
    models_root = tmp_path / "Models"
    build_root = make_legacy_build(models_root)
    path = models_root / existing
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}", encoding="utf-8")
    before = files_under(models_root)

    with pytest.raises(ValueError):
        importer.import_legacy_build(build_root, dry_run=False)

    assert files_under(models_root) == before


def test_refuses_a_folder_without_checkpoints(tmp_path):
    build_root = tmp_path / "Models" / "V1"
    (build_root / "legacy_import").mkdir(parents=True)

    with pytest.raises(ValueError, match="No legacy checkpoints"):
        importer.import_legacy_build(build_root, dry_run=False)

    assert not (tmp_path / "Models" / "builds.json").exists()
