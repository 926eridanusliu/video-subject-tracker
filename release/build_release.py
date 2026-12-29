"""Build the small public, local-only v17 download without user media or research data."""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "release" / "dist"
ARCHIVE = OUT / "video-subject-tracker-local-v17.zip"
PREFIX = "video-subject-tracker-local-v17/"
FILES = [
    "server.py", "requirements.txt", "models/editorial_v1.pt",
    "app/__init__.py", "app/backend/__init__.py", "app/backend/server.py",
    "src/__init__.py", "src/pipelines/__init__.py", "src/pipelines/baseline.py", "src/pipelines/media.py",
    "src/recommendation/__init__.py", "src/recommendation/visual_features.py",
    "src/recommendation/ranker.py", "src/recommendation/editorial_model.py",
    "src/recommendation/online_decision.py", "src/tracking/__init__.py",
    "src/tracking/keyframes.py", "src/tracking/repair.py", "src/rendering/__init__.py",
    "src/rendering/text_overlay.py",
    "release/README_FOR_VISITORS.md", "release/start-mac.command",
    "release/start-windows.bat", "release/run-server.bat",
]
FILES += [
    str(path.relative_to(ROOT)) for path in sorted((ROOT / "app/frontend").iterdir())
    if path.is_file() and path.name != "demos.json"
]
NAMES = {
    "release/README_FOR_VISITORS.md": "README.md",
    "release/start-mac.command": "start-mac.command",
    "release/start-windows.bat": "start-windows.bat",
    "release/run-server.bat": "run-server.bat",
}
EXPECTED_MODEL_SHA = "5cc9150bff7c14f4edf661bc48695f6e2a6ce0e6dbcb145d5dee3d4d0d48ba22"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    if digest(ROOT / "models/editorial_v1.pt") != EXPECTED_MODEL_SHA:
        raise RuntimeError("Editorial model SHA-256 mismatch")
    OUT.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE, "w", compression=ZIP_DEFLATED, compresslevel=9) as bundle:
        for relative in FILES:
            source = ROOT / relative
            if not source.is_file():
                raise FileNotFoundError(source)
            name = NAMES.get(relative, relative)
            info = ZipInfo(PREFIX + name)
            info.date_time = (2026, 12, 25, 0, 0, 0)
            info.compress_type = ZIP_DEFLATED
            info.external_attr = (0o755 if name == "start-mac.command" else 0o644) << 16
            bundle.writestr(info, source.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
    checksum = digest(ARCHIVE)
    (OUT / "SHA256SUMS.txt").write_text(f"{checksum}  {ARCHIVE.name}\n", encoding="ascii")
    print(f"{ARCHIVE} ({ARCHIVE.stat().st_size} bytes)\nSHA-256 {checksum}")


if __name__ == "__main__":
    main()
