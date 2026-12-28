# Day 9 track-level recommendation review

Each whole video was tracked with OpenCV MIL from one seed only: boat 1s #1 and grapes 2s #2. No detector or recommender was trained, and no threshold was tuned on these videos. The 4s boat and 8s grape boxes are used only for post hoc comparison. Intermediate boxes are tracker boxes, not newly numbered detector proposals.

| Video | Single seed | Track ID | Output span | Visual check |
|---|---|---|---|---|
| Boat (`4439948`) | 1s #1 | `boat_4439948_01` | 1.000–7.867s | Same boat remains within the box through the last frame. The box becomes too wide as the boat recedes. No object switch seen. |
| Grapes (`6945213`) | 2s #2 | `grapes_6945213_01` | 2.002–13.146s | Box remains on the grape bunch, with fingers also inside it. No switch onto the forearm is visible in the one-second previews. Coverage is incomplete at some points. |

At 4s the propagated boat box has IoU 0.119 with the reviewed #1 box and center distance 7.9 px. At 8s the propagated grape box has IoU 0.397 with the reviewed #2 box and center distance 45.7 px. The low overlap indicates box size/position error; the preview frames show the original object inside both propagated boxes. The tracker reports no lost update. These two frame comparisons do not establish exact localization quality at every intermediate frame.

The recommendation state remains active across the continuous visible track and stops at the final sampled video frame. The output contains 0.2-second samples plus the exact reviewed-comparison frames and final frame. A tracker failure would be marked `recommended_tracking_lost`; it would not be silently treated as an object exit.

Files:

- `trajectory.csv`: timestamp, propagated box, single seed candidate ID, stable track ID and recommendation state. `initialized_here` is 1 only at 1s or 2s.
- `posthoc_comparison.csv`: tracked vs. reviewed boxes at 4s and 8s. Neither box resets the tracker.
- `preview_contact_sheet.jpg`: one-second visual checkpoints for both tracks.
- Per-second JPEGs: image-space overlays of each predicted box.

Reproduce from the project `work/` folder with:

```sh
<EARLY_PROJECT_ROOT>/.venv/bin/python day9_trajectory_review.py
```
