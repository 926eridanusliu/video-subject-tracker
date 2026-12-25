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
    "server.py", "render.py", "recommend_video_v17.py",
    "day6_visual_features.py", "day8_pretrained_ranker.py",
    "day9_editorial_train.py", "day9_editorial_online.py",
    "requirements.txt", "model/editorial_v1.pt",
    "release/README_FOR_VISITORS.md", "release/start-mac.command",
    "release/start-windows.bat", "release/run-server.bat",
]
FILES += [str(path.relative_to(ROOT)) for path in sorted((ROOT / "static").iterdir()) if path.is_file()]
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
    if digest(ROOT / "model/editorial_v1.pt") != EXPECTED_MODEL_SHA:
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
