"""Experimental v4 fit on the reviewed v3 blind set; never an accuracy estimate.

The v3 blind inference and its fingerprints remain unchanged. Every source
candidate label is recorded in the tracked CSV; unlabelled candidates are not
implicitly negative. The resulting model is not connected to the UI.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import torch
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)

from train_editorial_v3 import make_data, sha256, train

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round-dir', type=Path, default=HERE / 'data/new_blind_v3_20261220')
    parser.add_argument('--labels', type=Path,
                        default=HERE / 'training_rounds/2026-12-20/v3_blind_reviewed_labels.csv')
    parser.add_argument('--video-dir', type=Path, default=Path.home() / 'Downloads')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'data/new_blind_v3_20261220/train_v4')
    parser.add_argument('--base-model', type=Path, default=HERE / 'model/editorial_v3_candidate.pt')
    parser.add_argument('--epochs', type=int, default=180)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(23)
    torch.set_num_threads(4)
    reviewed_copy = args.round_dir / 'reviewed_labels.csv'
    if reviewed_copy.exists() and sha256(reviewed_copy) != sha256(args.labels):
        raise ValueError('Local label snapshot changed')
    shutil.copyfile(args.labels, reviewed_copy)
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    detector = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval().cpu()
    detector.requires_grad_(False)
    new, audit = make_data(args.round_dir, args.video_dir, detector, weights)
    torch.save(new, args.output_dir / 'new_frozen_features.pt')
    old = torch.load(HERE / 'data/blind_v2_20261220/old_34_features.pt',
                     map_location='cpu', weights_only=False)
    old += torch.load(HERE / 'data/blind_v2_20261220/train_v3b/new_frozen_features.pt',
                      map_location='cpu', weights_only=False)
    assert len(old) == 57 and len(new) == len(list(csv.DictReader(args.labels.open())))
    net, history, summary, predictions = train(
        old, new, args.base_model, args.epochs,
        candidate_weight=2.0, new_video_weight=2.0,
        learning_rate=0.0001, positive_weight=2.0)
    model_file = args.output_dir / 'editorial_v4_candidate.pt'
    torch.save(dict(state_dict=net.state_dict(), base_sha256=sha256(args.base_model),
                    label_manifest_sha256=sha256(args.labels), epochs=args.epochs,
                    seed=23, training_scope='reviewed cases only'), model_file)
    for name, records in [('audit.csv', audit), ('case_predictions.csv', predictions),
                          ('history.csv', history)]:
        with (args.output_dir / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({'model': str(model_file), 'summary': summary}, indent=2), flush=True)


if __name__ == '__main__':
    main()
