"""Build a static public landing page and copy only the audited local ZIP."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent
DIST = SOURCE / "dist"
BUNDLE = ROOT / "release/dist/video-subject-tracker-local-v17.zip"


def main() -> None:
    if not BUNDLE.is_file():
        raise FileNotFoundError("Run python3 release/build_release.py first")
    digest = hashlib.sha256(BUNDLE.read_bytes()).hexdigest()
    DIST.mkdir(exist_ok=True)
    html = (SOURCE / "index.html").read_text(encoding="utf-8")
    (DIST / "index.html").write_text(html.replace("__CHECKSUM__", digest), encoding="utf-8")
    for name in ("style.css", "app.js"):
        shutil.copyfile(SOURCE / name, DIST / name)
    assets = DIST / "assets"
    assets.mkdir(exist_ok=True)
    for name in ("cat_showcase.webm", "cat_showcase_poster.jpg"):
        shutil.copyfile(SOURCE / "assets" / name, assets / name)
    shutil.copyfile(BUNDLE, DIST / BUNDLE.name)
    print(f"{DIST}: ZIP {BUNDLE.stat().st_size} bytes, SHA-256 {digest}")


if __name__ == "__main__":
    main()
