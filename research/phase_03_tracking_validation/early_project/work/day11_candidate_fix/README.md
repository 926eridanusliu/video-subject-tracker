# Day 11 candidate and online recommendation regression

From `<EARLY_PROJECT_ROOT>/`:

```bash
.venv/bin/python work/day11_candidate_fix/recommend_video_v8.py /absolute/path/to/video.mp4 --output-dir work/day11_candidate_fix/manual_run
```

The output directory must be empty. The command reads the video in playback order and writes one row for each integer second and the final frame. It loads the existing frozen `editorial_v1.pt`; it does not train. The final script SHA-256 is `86c4c8f566bba93a93528fb8154380cf5c9d9dda9e06b7265f323525f6440f17`; model SHA-256 is `5cc9150bff7c14f4edf661bc48695f6e2a6ce0e6dbcb145d5dee3d4d0d48ba22`.

`timeline.csv` separates `model_decision` and `model_selected_candidate_ids` from `policy_selected_candidate_ids`, final `decision`, `online_recommended_candidate_ids`, and `online_track_ids`. `candidates.csv` includes source, coordinates, detector proposal score, editorial score, raw model selection, policy selection, online selection, and stable track ID. All scores are uncalibrated. `rpn_class_agnostic` and `rpn_grabcut_extended` use a placeholder 0.25 proposal score as a model feature, not an object probability. `tile_split_detector` is a new detection from a current-frame crop.

`before/` contains sealed pre-change outputs for the three newly reviewed videos; the previous five are under `../day11_postreview_fix/second_pass/regression_v4/`. `after_v8/` is the complete final eight-video regression. `compare_v8_*.jpg` shows every checkpoint before and after. `regression_manifest_v8.json` records input and code hashes, while `checkpoint_comparison_v8.csv` and `comparison_summary_v8.json` provide machine-readable comparisons. `REPORT.md` explains outcomes and limits.

The RPN rescue, GrabCut expansion, split detection, sparse foreground selection, and online continuity checks are reviewed-video development rules. The split rule can yield incomplete boxes for overlapping animals; GrabCut can include nearby ground. The old editorial model still does not itself select the two large birds at the reviewed 3-second frame. These eight videos must not be reported as new blind-test evidence.
