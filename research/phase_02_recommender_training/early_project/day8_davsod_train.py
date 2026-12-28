r"""Day 8: inspect DAVSOD image/mask pairs and train a small saliency warm-up.

This learns where visually salient objects are. It does NOT learn the final
editorial decision of whether a text-follow effect is appropriate.

Usage:
    python day8_davsod_train.py inspect --data /path/to/extracted/Training\ Set
    python day8_davsod_train.py train --data /path/to/extracted/Training\ Set \
        --out day8_davsod_run --stride 5 --epochs 4
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_DIRS = {"images", "image", "imgs", "img", "rgb", "frames", "frame"}
MASK_DIRS = {"gt_object_level", "gt", "groundtruth", "ground_truth", "masks", "mask", "labels", "label"}
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class Pair:
    sequence: str
    stem: str
    image: Path
    mask: Path


def _sequence_for(path: Path) -> str:
    parent = path.parent
    if parent.name.lower() in IMAGE_DIRS | MASK_DIRS:
        parent = parent.parent
    return parent.name


def find_pairs(root: Path) -> tuple[list[Pair], dict]:
    if not root.is_dir():
        raise ValueError(f"No dataset directory: {root}")
    images: dict[tuple[str, str], Path] = {}
    masks: dict[tuple[str, str], Path] = {}
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in ALLOWED_SUFFIXES:
            continue
        dirs = {s.lower() for s in p.relative_to(root).parts[:-1]}
        key = (_sequence_for(p), p.stem.lower())
        if dirs & MASK_DIRS and p.suffix.lower() in {".png", ".bmp"}:
            masks.setdefault(key, p)
        elif (dirs & IMAGE_DIRS) and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            images.setdefault(key, p)
    keys = sorted(images.keys() & masks.keys())
    pairs = [Pair(k[0], k[1], images[k], masks[k]) for k in keys]
    stats = {
        "images_found": len(images), "masks_found": len(masks),
        "paired": len(pairs), "image_only": len(images.keys() - masks.keys()),
        "mask_only": len(masks.keys() - images.keys()),
        "sequences": dict(Counter(p.sequence for p in pairs)),
    }
    return pairs, stats


def load_mask(path: Path, size: tuple[int, int]) -> Image.Image:
    with Image.open(path) as src:
        # DAVSOD GT_object_level is a binary PNG: black background, white object.
        # RGB or palette masks are accepted, but must be visually checked first.
        rgb = np.asarray(src.convert("RGB"))
        binary = (rgb.max(axis=2) > 0).astype(np.uint8) * 255
    return Image.fromarray(binary, mode="L").resize(size, Image.Resampling.NEAREST)


def inspect(pairs: list[Pair], stats: dict, out: Path) -> None:
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if not pairs:
        raise ValueError("No paired JPG/PNG frames found. Inspect the archive structure.")
    out.mkdir(parents=True, exist_ok=True)
    examples = []
    for p in [pairs[0], pairs[len(pairs)//2], pairs[-1]]:
        with Image.open(p.image) as src:
            frame = ImageOps.exif_transpose(src).convert("RGB")
        with Image.open(p.mask) as src:
            raw = np.asarray(src.convert("RGB"))
            raw_size = src.size
        foreground = (raw.max(axis=2) > 0)
        if frame.size != raw_size:
            raise ValueError(f"Size mismatch: {p.image} and {p.mask}")
        overlay = np.asarray(frame).copy()
        overlay[foreground] = (0.55 * overlay[foreground] + 0.45 * np.array([255, 40, 50])).astype(np.uint8)
        save_path = out / f"inspect_{p.sequence}_{p.stem}.jpg"
        Image.fromarray(overlay).save(save_path, quality=90)
        examples.append({"sequence": p.sequence, "frame": p.stem,
                         "foreground_fraction": round(float(foreground.mean()), 4),
                         "preview": str(save_path)})
    print("Sample overlays:", json.dumps(examples, ensure_ascii=False, indent=2))
    print("Check red regions are actual intended salient objects BEFORE training.")


class FramesDataset:
    def __init__(self, pairs: list[Pair], size: tuple[int, int]):
        self.pairs, self.size = pairs, size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        import torch
        p = self.pairs[idx]
        with Image.open(p.image) as src:
            frame = ImageOps.exif_transpose(src).convert("RGB").resize(self.size, Image.Resampling.BILINEAR)
        mask = load_mask(p.mask, self.size)
        x = torch.from_numpy(np.asarray(frame, dtype=np.float32).transpose(2, 0, 1).copy()) / 255.0
        y = torch.from_numpy(np.asarray(mask, dtype=np.float32)[None].copy()) / 255.0
        return x, y


def make_model():
    import torch.nn as nn

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(inplace=True),
                             nn.Conv2d(b, b, 3, padding=1), nn.ReLU(inplace=True))

    class SmallUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = block(3, 16)
            self.b = block(16, 32)
            self.c = block(32, 64)
            self.d = block(64, 128)
            self.pool = nn.MaxPool2d(2)
            self.up_c = block(128 + 64, 64)
            self.up_b = block(64 + 32, 32)
            self.up_a = block(32 + 16, 16)
            self.head = nn.Conv2d(16, 1, 1)

        def forward(self, x):
            import torch.nn.functional as F
            a = self.a(x)
            b = self.b(self.pool(a))
            c = self.c(self.pool(b))
            d = self.d(self.pool(c))
            x = self.up_c(torch.cat((F.interpolate(d, size=c.shape[-2:]), c), dim=1))
            x = self.up_b(torch.cat((F.interpolate(x, size=b.shape[-2:]), b), dim=1))
            x = self.up_a(torch.cat((F.interpolate(x, size=a.shape[-2:]), a), dim=1))
            return self.head(x)

    import torch
    return SmallUNet()


def split_by_video(pairs: list[Pair], seed: int) -> tuple[list[Pair], list[Pair], list[str]]:
    names = sorted({p.sequence for p in pairs})
    if len(names) < 2:
        raise ValueError("Need at least two whole sequences to keep validation video separate.")
    random.Random(seed).shuffle(names)
    val_names = set(names[:max(1, round(len(names) * 0.2))])
    return ([p for p in pairs if p.sequence not in val_names],
            [p for p in pairs if p.sequence in val_names], sorted(val_names))


def train(pairs: list[Pair], args) -> None:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    torch.manual_seed(args.seed)
    sampled = []
    by_seq: dict[str, list[Pair]] = {}
    for p in pairs:
        by_seq.setdefault(p.sequence, []).append(p)
    for group in by_seq.values():
        sampled.extend(sorted(group, key=lambda p: p.stem)[::args.stride])
    train_pairs, val_pairs, val_names = split_by_video(sampled, args.seed)
    print(f"Sampled frames: {len(sampled)}; train {len(train_pairs)}, validation {len(val_pairs)}")
    print("Held-out whole sequences:", val_names)
    device = "cuda" if torch.cuda.is_available() else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    size = (args.width, args.height)
    train_loader = DataLoader(FramesDataset(train_pairs, size), batch_size=args.batch_size,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(FramesDataset(val_pairs, size), batch_size=args.batch_size,
                            shuffle=False, num_workers=0)
    model = make_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    history = []
    best = -1.0
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            probs = torch.sigmoid(logits)
            bce = F.binary_cross_entropy_with_logits(logits, y)
            dice = 1 - (2 * (probs * y).sum((1,2,3)) + 1).div(
                probs.sum((1,2,3)) + y.sum((1,2,3)) + 1).mean()
            loss = bce + dice
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
            count += len(x)
        model.eval()
        inter, union, val_loss, val_count = 0, 0, 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x.to(device))
                val_loss += F.binary_cross_entropy_with_logits(logits, y.to(device)).item() * len(x)
                val_count += len(x)
                pred = torch.sigmoid(logits) > 0.5
                truth = y.to(device) > 0.5
                inter += int((pred & truth).sum())
                union += int((pred | truth).sum())
        iou = inter / union if union else 1.0
        row = {"epoch": epoch, "train_loss": round(total/count, 5),
               "val_bce": round(val_loss/val_count, 5), "val_pixel_iou": round(iou, 5),
               "elapsed_seconds": round(time.monotonic() - start, 1)}
        history.append(row)
        print(row, flush=True)
        if iou > best:
            best = iou
            torch.save({"state_dict": model.state_dict(), "size": size,
                        "val_sequences": val_names, "seed": args.seed}, args.out / "best_saliency.pt")
    with (args.out / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    manifest = {"task": "DAVSOD visual saliency warm-up; not editorial recommendation",
                "data_root": str(args.data), "train_sequences": sorted(set(p.sequence for p in train_pairs)),
                "val_sequences": val_names, "sampled_train_frames": len(train_pairs),
                "sampled_val_frames": len(val_pairs), "best_val_pixel_iou": best,
                "args": {"stride": args.stride, "epochs": args.epochs, "seed": args.seed,
                         "width": args.width, "height": args.height, "batch_size": args.batch_size},
                "sample_pairs_sha256": hashlib.sha256("\n".join(
                    str(p.image) + ":" + str(p.mask) for p in sampled).encode()).hexdigest()}
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "train"):
        p = sub.add_parser(name)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--out", type=Path, default=Path("day8_davsod_run"))
        if name == "train":
            p.add_argument("--stride", type=int, default=5)
            p.add_argument("--epochs", type=int, default=4)
            p.add_argument("--batch-size", type=int, default=8)
            p.add_argument("--width", type=int, default=256)
            p.add_argument("--height", type=int, default=144)
            p.add_argument("--lr", type=float, default=1e-3)
            p.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.command == "train" and (args.stride < 1 or args.epochs < 1 or args.width % 8 or args.height % 8):
        parser.error("stride/epochs must be positive and dimensions divisible by 8")
    pairs, stats = find_pairs(args.data)
    if args.command == "inspect":
        inspect(pairs, stats, args.out)
    else:
        if not pairs:
            parser.error("No paired JPG/PNG frames found; inspect the directory first")
        train(pairs, args)


if __name__ == "__main__":
    main()
