"""Check the frozen baselines and the complete Day 12 regression outputs."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_hashes(manifest_name):
    manifest = json.loads((HERE / manifest_name).read_text())
    hashes = manifest["before_artifacts_sha256"]
    for name, expected in hashes.items():
        path = HERE / name
        assert path.is_file(), path
        assert digest(path) == expected, path
    return len(hashes)


frozen_three = verify_hashes("before_manifest.json")
frozen_eight = verify_hashes("before_eight_manifest.json")
manifest = json.loads((HERE / "run_eleven_v16_manifest.json").read_text())
assert digest(HERE / "recommend_video_v16.py") == manifest["script_sha256"]
model_paths = list(Path("<EARLY_PROJECT_ROOT>/work/day9_editorial").rglob("editorial_v1.pt"))
assert len(model_paths) == 1
assert digest(model_paths[0]) == manifest["weight_sha256"]
assert len(manifest["units"]) == 11

units = {}
for item in manifest["units"]:
    name = item["unit"]
    before = list(csv.DictReader((Path(item["before"]) / "timeline.csv").open()))
    after_dir = Path(item["after"])
    after = list(csv.DictReader((after_dir / "timeline.csv").open()))
    assert len(after) == len(before)
    assert [row["frame_index"] for row in before] == [row["frame_index"] for row in after]
    assert (after_dir / "candidates.csv").is_file()
    assert (after_dir / "run.log").is_file()
    assert (after_dir / "version_config.json").is_file()
    assert all(row["read_status"] == "ok" and not row["error"] for row in after)
    assert all(len([value for value in row["online_track_ids"].split(";") if value]) <= 5 for row in after)
    assert all((after_dir / row["preview_file"]).is_file() for row in after)
    assert (HERE / f"compare_v16_{name}.jpg").is_file()
    units[name] = {"checkpoints": len(after), "errors": 0}

result = {
    "frozen_three_files_verified": frozen_three,
    "frozen_eight_files_verified": frozen_eight,
    "script_sha256": manifest["script_sha256"],
    "weight_sha256": manifest["weight_sha256"],
    "units": units,
    "total_checkpoints": sum(value["checkpoints"] for value in units.values()),
}
(HERE / "verification_v16.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(result, ensure_ascii=False, indent=2))
