"""Fit an experimental recall-focused candidate from reviewed checkpoints.

The current application and editorial_v1.pt remain unchanged. This script uses
only explicitly reviewed candidate labels; empty candidate cells are unreviewed.
An invalid box is a negative candidate-selection label, not a negative label
for the subject itself.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)

from day9_editorial_train import EditorialNet, dedupe_selected
from recommend_video_v17 import feature_data, resize

HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def ids(raw: str) -> set[str]:
    return set(filter(None, raw.split(';')))


def candidates(row: dict) -> list[dict]:
    return [dict(id=z['candidate_id'], box=z['box_xyxy'],
                 score=z['proposal_score_uncalibrated'], source=z['source'])
            for z in json.loads(row['candidates_json'] or '[]')]


def make_data(round_dir: Path, videos: Path, detector, weights) -> tuple[list[dict], list[dict]]:
    manifest = json.loads((round_dir / 'manifest.json').read_text())
    reviews = list(csv.DictReader((round_dir / 'reviewed_labels.csv').open()))
    if len(reviews) != len({(r['video_id'], r['frame_index']) for r in reviews}):
        raise ValueError('Duplicate reviewed frame')
    by_video = defaultdict(dict)
    for review in reviews:
        by_video[review['video_id']][int(review['frame_index'])] = review
    if set(by_video) != {v['id'] for v in manifest['videos']}:
        raise ValueError('Reviewed video set and manifest differ')
    data, audit = [], []
    for entry in manifest['videos']:
        video_id = entry['id']
        source = videos / entry['filename']
        if sha256(source) != entry['sha256']:
            raise ValueError(f'Video hash changed: {source.name}')
        timeline_path = round_dir / video_id / 'inference/timeline.csv'
        if not timeline_path.exists():
            timeline_path = round_dir / video_id / 'timeline.csv'
        timeline = list(csv.DictReader(timeline_path.open()))
        cap = cv2.VideoCapture(str(source))
        try:
            past = []
            for row in timeline:
                frame_index = int(row['frame_index'])
                items = candidates(row)
                if frame_index in by_video[video_id]:
                    review = by_video[video_id][frame_index]
                    if row['read_status'] != 'ok' or row['error']:
                        raise ValueError(f'Unusable inference row: {video_id} {frame_index}')
                    positive = ids(review['positive_ids'])
                    negative = ids(review['negative_ids'])
                    invalid = ids(review['invalid_ids'])
                    available = {z['id'] for z in items}
                    if (positive | negative | invalid) - available:
                        raise ValueError(f'Reviewed candidate missing: {video_id} {frame_index}')
                    if positive & negative or positive & invalid or negative & invalid:
                        raise ValueError(f'Conflicting candidate labels: {video_id} {frame_index}')
                    branch = review['branch_label']
                    if branch not in ('recommend', 'none', 'invalid_candidate') or (branch == 'recommend') != bool(positive):
                        raise ValueError(f'Branch/candidate conflict: {video_id} {frame_index}')
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    ok, original = cap.read()
                    if not ok:
                        raise ValueError(f'Cannot read frame: {video_id} {frame_index}')
                    frame = resize(original)
                    pack = feature_data(detector, weights, frame, items,
                                        float(row['time_s']), past)
                    labels = {**{key: 1 for key in positive},
                              **{key: 0 for key in negative | invalid}}
                    data.append(dict(case=f'{video_id}_{frame_index}', video=video_id,
                                     items=items, features=pack['features'], scene=pack['scene'],
                                     labels=labels, case_label=branch))
                    audit.append(dict(video=video_id, frame=frame_index, branch=branch,
                                      positive=';'.join(sorted(positive)), negative=';'.join(sorted(negative)),
                                      invalid=';'.join(sorted(invalid)),
                                      unreviewed=';'.join(sorted(available - positive - negative - invalid)),
                                      source=review['label_source']))
                    print(f'features {video_id} frame={frame_index} branch={branch} candidates={len(items)}', flush=True)
                if row['read_status'] == 'ok' and not row['error']:
                    past.extend((float(row['time_s']), item['box']) for item in items)
        finally:
            cap.release()
    if len(data) != len(reviews):
        raise ValueError('Some reviewed frames were not extracted')
    return data, audit


def forward(net: EditorialNet, case: dict):
    features = case['features']
    if features:
        a, b, c, g = (torch.stack([x[i] for x in features]) for i in range(4))
    else:
        a, b, c, g = (torch.zeros(1, 1024), torch.zeros(1, 1024),
                       case['scene'].clone()[None], torch.zeros(1, 10))
    return net(a, b, c, g, has_candidates=bool(features))


def report(net: EditorialNet, cases: list[dict], group: str) -> tuple[list[dict], dict]:
    net.eval()
    rows = []
    with torch.inference_mode():
        for case in cases:
            scores, branch = forward(net, case)
            probs = branch.softmax(0)
            status = ['recommend', 'none', 'invalid_candidate', 'out_of_scope'][int(probs.argmax())]
            if float(probs.max()) < .5:
                status = 'uncertain'
            selected = dedupe_selected(case['items'], scores.sigmoid().tolist()) if status == 'recommend' else []
            chosen = {z['id'] for z in selected}
            rows.append(dict(group=group, case=case['case'], expected=case['case_label'], predicted=status,
                             positive=';'.join(key for key, value in case['labels'].items() if value == 1),
                             negative=';'.join(key for key, value in case['labels'].items() if value == 0),
                             selected=';'.join(sorted(chosen)),
                             branch_probs=';'.join(f'{x:.3f}' for x in probs.tolist())))
    branch_match = sum(r['predicted'] == r['expected'] for r in rows)
    positive_hits = sum(set(ids(r['positive'])) <= ids(r['selected']) for r in rows if r['positive'])
    positive_cases = sum(bool(r['positive']) for r in rows)
    negative_leaks = sum(bool(ids(r['negative']) & ids(r['selected'])) for r in rows)
    return rows, dict(group=group, cases=len(rows), branch_matches=branch_match,
                      positive_cases=positive_cases, positive_cases_selected=positive_hits,
                      explicit_negative_leaks=negative_leaks,
                      note='Training cases only; not independent accuracy')


def train(old: list[dict], new: list[dict], base: Path, epochs: int,
          candidate_weight: float, new_video_weight: float, learning_rate: float,
          positive_weight: float):
    net = EditorialNet().cpu()
    net.load_state_dict(torch.load(base, map_location='cpu', weights_only=False)['state_dict'])
    before_old, old_before = report(net, old, 'old_before')
    before_new, new_before = report(net, new, 'new_before')
    optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=.03)
    all_cases = old + new
    new_videos = {case['video'] for case in new}
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        optimizer.zero_grad()
        by_video = defaultdict(list)
        for case in all_cases:
            scores, branch = forward(net, case)
            target = torch.tensor([['recommend', 'none', 'invalid_candidate', 'out_of_scope'].index(case['case_label'])])
            loss = F.cross_entropy(branch[None], target)
            if case['case_label'] == 'recommend':
                loss = positive_weight * loss
            candidate_losses = [F.binary_cross_entropy_with_logits(
                                    scores[i], torch.tensor(float(case['labels'][item['id']])),
                                    pos_weight=torch.tensor(positive_weight))
                                for i, item in enumerate(case['items']) if item['id'] in case['labels']]
            if candidate_losses:
                loss = loss + candidate_weight * torch.stack(candidate_losses).mean()
            by_video[case['video']].append(loss)
        weighted = [(new_video_weight if video in new_videos else 1.0,
                     torch.stack(losses).mean()) for video, losses in by_video.items()]
        total = sum(w * loss for w, loss in weighted) / sum(w for w, _ in weighted)
        total.backward()
        optimizer.step()
        if epoch in (1, 20, 40, 60, 80, 100, epochs):
            history.append(dict(epoch=epoch, training_loss=round(float(total.detach()), 6)))
            print(f'epoch {epoch} training_loss={history[-1]["training_loss"]}', flush=True)
    after_old, old_after = report(net, old, 'old_after')
    after_new, new_after = report(net, new, 'new_after')
    return net, history, [old_before, new_before, old_after, new_after], before_old + before_new + after_old + after_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round-dir', type=Path, required=True)
    parser.add_argument('--video-dir', type=Path, required=True)
    parser.add_argument('--old-features', type=Path, required=True)
    parser.add_argument('--cached-new-features', type=Path,
                        help='Reuse frozen feature tensors only when their reviewed frame IDs match the current labels')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--base-model', type=Path, default=HERE / 'model/editorial_v1.pt')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--candidate-weight', type=float, default=1.)
    parser.add_argument('--new-video-weight', type=float, default=2.)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--positive-weight', type=float, default=2.)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(19)
    torch.set_num_threads(4)
    if args.cached_new_features:
        new = torch.load(args.cached_new_features, map_location='cpu', weights_only=False)
        reviews = list(csv.DictReader((args.round_dir / 'reviewed_labels.csv').open()))
        expected = {f"{r['video_id']}_{r['frame_index']}" for r in reviews}
        if len(new) != len(reviews) or {case['case'] for case in new} != expected:
            raise ValueError('Cached features do not match reviewed frames')
        by_case = {case['case']: case for case in new}
        for review in reviews:
            case = by_case[f"{review['video_id']}_{review['frame_index']}"]
            expected_labels = {**{key: 1 for key in ids(review['positive_ids'])},
                               **{key: 0 for key in ids(review['negative_ids']) | ids(review['invalid_ids'])}}
            if case['case_label'] != review['branch_label'] or case['labels'] != expected_labels:
                raise ValueError(f"Cached labels changed: {case['case']}")
        audit = [dict(video=case['video'], frame=case['case'].rsplit('_', 1)[-1],
                      branch=case['case_label'], positive=';'.join(k for k, v in case['labels'].items() if v),
                      negative=';'.join(k for k, v in case['labels'].items() if not v),
                      invalid='', unreviewed='', source='cached_verified_frame_ids') for case in new]
    else:
        weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        detector = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval().cpu()
        detector.requires_grad_(False)
        new, audit = make_data(args.round_dir, args.video_dir, detector, weights)
    torch.save(new, output / 'new_frozen_features.pt')
    old = torch.load(args.old_features, map_location='cpu', weights_only=False)
    net, history, summary, predictions = train(old, new, args.base_model, args.epochs,
                                               args.candidate_weight, args.new_video_weight,
                                               args.learning_rate, args.positive_weight)
    torch.save(dict(state_dict=net.state_dict(), base_sha256=sha256(args.base_model),
                    label_manifest_sha256=sha256(args.round_dir / 'reviewed_labels.csv'),
                    epochs=args.epochs, candidate_weight=args.candidate_weight,
                    new_video_weight=args.new_video_weight, learning_rate=args.learning_rate,
                    positive_weight=args.positive_weight,
                    seed=19, training_scope='reviewed cases only'), output / 'editorial_v3_candidate.pt')
    for name, records in (('audit.csv', audit), ('case_predictions.csv', predictions), ('history.csv', history)):
        with (output / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
