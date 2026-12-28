"""Run the five frozen full-video units once, then hash raw artifacts.

Reads pre_run_manifest.json, which was written before inference. The Day 10
entry is invoked unchanged. This driver contains no reviewer labels or rules.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ROOT = WORK.parent
MANIFEST = json.loads((HERE / "pre_run_manifest.json").read_text())
ENTRY = WORK / "day10_recommender/recommend_video.py"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    assert MANIFEST["stage"] == "frozen_before_any_day11_inference"
    for name, expected in MANIFEST["model_and_code_sha256"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        if sha256(path) != expected:
            raise RuntimeError(f"Frozen inference dependency changed: {path}")
    records = []
    for video in MANIFEST["videos"]:
        source = Path(video["source_path"])
        if sha256(source) != video["sha256"]:
            raise RuntimeError(f"Input changed: {source}")
        output = HERE / "raw_runs" / video["unit_id"]
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite first pass: {output}")
        command = [sys.executable, str(ENTRY), str(source), "--interval", "1", "--output-dir", str(output)]
        print(f"RUN {video['unit_id']} {source.name}", flush=True)
        subprocess.run(command, check=True, cwd=ROOT)
        files = sorted(p for p in output.rglob("*") if p.is_file())
        if not files:
            raise RuntimeError(f"No output for {video['unit_id']}")
        records.append({"unit_id": video["unit_id"], "input_sha256": video["sha256"],
                        "files": {str(p.relative_to(HERE)): sha256(p) for p in files}})
        print(f"SEALED {video['unit_id']} files={len(files)}", flush=True)
    record = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "stage": "raw_first_pass_closed_before_baseline_or_summary",
              "manifest_sha256": sha256(HERE / "pre_run_manifest.json"),
              "units": records}
    with (HERE / "first_pass_artifact_hashes.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
    print("FIRST PASS SEALED", flush=True)


if __name__ == "__main__":
    main()
