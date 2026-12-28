# Day 9 PyTorch editorial recommender v1

This is the first model fitted to human-reviewed **text-follow recommendation** labels. Day 8's ranker remains a DAVSOD saliency baseline; Day 9's rule postprocessor remains a separate baseline. The new model uses a frozen Faster R-CNN ROI encoder and trains only a small PyTorch head. It is an exploratory prototype, not an estimated generalization result.

## Audited data

`training_manifest.csv` includes video ID, case ID, time, candidate ID, reviewed status, source, eligibility, and exclusion reason. `audit_summary.json` reports 13 whole videos and 20 checkpoint cases. Training supervision contains 11 approved positive candidate rows and 16 explicit negative candidate rows: 2 coffee background boxes and 14 user-reviewed cake/grape boxes. These negatives refer only to the current candidate boxes at their stated checkpoints. There are also 3 `none` case rows, 1 `invalid_candidate` case row, and 5 case-level `out_of_scope` rows. The small animal's bad box is **not** a candidate negative. Coffee #3 is excluded as a duplicate. Eighty-five candidate rows lack individual review and are not candidate negatives. No conflicting reviewed candidate IDs were found.

All available reviewed video groups were used for fitting. Both checkpoints of each of the four new videos stay in the same group. These videos were already used in error discovery and rule design, so there is no untouched test set and no held-out accuracy claim.

## Model and inputs

For each current detector proposal, the frozen encoder supplies 1024-dimensional crop, 1.35x surrounding crop, and whole-frame vectors. Three learned 8-dimensional projections feed a 16-unit candidate MLP with six current box geometry values and four causal history values: age, count of previous matched observations, historical maximum normalized area, and presence of any match. Previous proposals are associated only by normalized position; detector class names, human track IDs, later reviewed boxes, and future frames are absent from model inputs. A 12-unit case head uses the scene projection and aggregate current candidate score to choose `recommend`, `none`, `invalid_candidate`, or `out_of_scope`; low branch confidence or no candidate above 0.5 yields `uncertain`. The five out-of-scope cases teach only this case branch, never the candidate scorer.

Seed 19, AdamW, 150 epochs, and class-balanced case loss are fixed in `day9_editorial_train.py`. `editorial_v1.pt` stores weights and configuration; `frozen_editorial_features.pt` stores extracted frozen vectors. The 0.5 candidate threshold is a prototype operating point, not calibrated from an independent set. Out-of-scope cases train only the case branch; the first version is intended for scenes with at most five clear possible subjects. A separate replay guard returns `uncertain` when the model selects more than five proposal boxes, which is only a conservative cap and does not count distinct subjects. Selected boxes with IoU >= 0.8 are grouped as duplicates, keeping the higher-confidence detector box without using a human duplicate label at inference.

## Observed training fit and errors

The weighted training loss falls to 0.0157. In the seen data, the final recommendation is cake #3 alone at both checkpoints, grape #2 alone at both checkpoints, boat #1 at 1s and 4s, and coffee #1 after duplicate suppression. The case head returns `none` for both shattered-cup checkpoints and clouds, and `invalid_candidate` for the small animal. The raw candidate head still scores duplicate coffee #3 highly; IoU-based duplicate suppression removes it from the final selection. These are training fits, not calibrated editorial probabilities.

`day9_editorial_online.py` replays the four new videos in time order. Only the model's own earlier selected proposals create OpenCV MIL tracks. Boat #1 is selected at 1s and matched at 4s (IoU 0.119); grape #2 is selected at 2s and matched at 8s (IoU 0.356); cake #3 is selected at 4s and matched at 22s (IoU 0.459). No hand/arm track is started by the retrained model. These are **training-video diagnostics**, not independent evaluation.

The one-seed trajectory review is a separate box-quality experiment. Its propagated box IoU against later reviewed boxes is 0.119 for the boat at 4s and 0.397 for grapes at 8s. Visually the objects remain in the boxes, but localization is imprecise. Recommendation decisions do not repair those tracking errors. The small-animal example remains a detector proposal failure.

## Files and reproduction

- `reviewed_candidate_negatives.csv`, `training_manifest.csv`, `audit_summary.json`: new user review, complete label provenance and video grouping.
- `frozen_editorial_features.pt`, `editorial_v1.pt`, `training_history.csv`: frozen inputs, learned weights, fitting trace.
- `case_predictions.csv`, `case_diagnostics.csv`: reviewed labels beside trained, saliency, and rule outputs; per-case error descriptions.
- `online_replay.csv`: causal replay at the four new videos' checkpoints.

From the project root:

```sh
.venv/bin/python day9_editorial_train.py audit
.venv/bin/python day9_editorial_train.py train
.venv/bin/python day9_editorial_online.py
.venv/bin/python day9_editorial_report.py
```

The next step is to obtain more independent complete videos with explicit negative candidates, `none`, and detector-failure cases, then reserve new whole videos for blind evaluation. The present training loss and checkpoint counts cannot establish accuracy on unseen videos.
