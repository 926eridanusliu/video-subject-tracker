"""Read-only instance-segmentation probe on already reviewed video frames.

This does not alter the online recommender, and never reads future frames to
make a current-frame decision. Outputs are diagnostics under an ignored data/
directory. A COCO checkpoint is loaded from an explicit local path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2

from recommend_video_v17 import resize


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_model(checkpoint: Path, min_size: int) -> torch.nn.Module:
    digest = sha256(checkpoint)
    if not digest.startswith('73cbd019'):
        raise ValueError(f'Unexpected official checkpoint digest: {digest}')
    model = maskrcnn_resnet50_fpn_v2(
        weights=None, weights_backbone=None, min_size=min_size, max_size=960)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.eval().cpu().requires_grad_(False)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--frames', type=int, nargs='+', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--min-side', type=int, default=540)
    parser.add_argument('--score-min', type=float, default=.25)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = load_model(args.checkpoint, args.min_side)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open: {args.video}')
    metadata = dict(source=str(args.video), source_sha256=sha256(args.video),
                    checkpoint_sha256=sha256(args.checkpoint), min_side=args.min_side,
                    score_min=args.score_min, frames=[])
    try:
        for index in args.frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, original = cap.read()
            if not ok:
                raise RuntimeError(f'Cannot decode frame {index}')
            frame = resize(original)
            tensor = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).copy()).permute(2, 0, 1).float() / 255
            start = time.perf_counter()
            with torch.inference_mode():
                result = model([tensor])[0]
            elapsed = time.perf_counter() - start
            display = frame.copy()
            instances = []
            for n, (box, score, label, mask) in enumerate(zip(
                    result['boxes'], result['scores'], result['labels'], result['masks']), 1):
                if float(score) < args.score_min or len(instances) >= 12:
                    break
                binary = (mask[0].numpy() >= .5).astype(np.uint8)
                ys, xs = np.where(binary)
                if not len(xs):
                    continue
                box_coords = [round(float(v), 1) for v in box]
                mask_bbox = [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)]
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                color = [(75, 220, 80), (250, 120, 40), (220, 70, 230), (80, 220, 230)][len(instances) % 4]
                cv2.drawContours(display, contours, -1, color, 2)
                x1, y1, x2, y2 = mask_bbox
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 1)
                cv2.putText(display, f'M{len(instances)+1} {score:.2f}',
                            (x1, max(20, y1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
                instances.append(dict(id=f'M{len(instances)+1}', score=round(float(score), 4),
                                      detector_label=int(label), box_xyxy=box_coords,
                                      mask_bbox_xyxy=mask_bbox, mask_pixels=int(binary.sum())))
            preview = f'f{index:06d}_mask.jpg'
            cv2.imwrite(str(args.output_dir / preview), display)
            row = dict(frame_index=index, elapsed_s=round(elapsed, 3),
                       frame_width=frame.shape[1], frame_height=frame.shape[0],
                       instances=instances, preview=preview)
            metadata['frames'].append(row)
            print(f'frame={index} elapsed={elapsed:.2f}s instances={len(instances)} '
                  f'labels={[x["detector_label"] for x in instances]}', flush=True)
    finally:
        cap.release()
    (args.output_dir / 'results.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
