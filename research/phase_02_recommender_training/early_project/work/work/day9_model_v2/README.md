# Day 9 reviewed check and conservative ranker iteration

## Inputs and data boundary

The four complete videos were reserved as whole-video checks in the Day 9 plan. The user's reviewed teacher advice is now recorded in `reviewed_labels.csv`. The labels were not used to fit or tune this postprocessor, but they were supplied while choosing the oversized-box and abstention safeguards, so this is a **diagnostic iteration, not an independent blind evaluation**. Both timestamps from a video remain one video unit.

The day-8 DAVSOD ranker is still a saliency ranker. Its frozen output is the baseline in `../day9_private/saliency_baseline.csv`; it was not retrained. `day9_model_v2.py` applies a fixed area penalty to the ranker's logits and abstains when a much smaller candidate remains plausible. It is a lightweight review aid, not a trained editorial recommender. Detector class names are written only as diagnostics.

## Outcome

After the user's correction, the baseline top candidate matches the reviewed answer for both boat points and both still-fruit checkpoints, but chooses the wrong box for both cake points and both grape points (4/8 cases).

The postprocessor routes cake 4s, cake 22s and grape 2s to `uncertain`, which avoids an automatic wrong box but does not solve those cases. It still proposes grape #1 at 8s, while the reviewed answer is #2. It recommends the correct numbered candidate for both boat points and both still-fruit points. Do not report this as a model accuracy gain: the iteration is small, designed after seeing the reviewed errors, and the videos are not an untouched test set anymore.

## Next model change

The dominant failures are semantic and proposal-quality failures: the largest saliency response is a table/hand, while the preferred cake or grape box is less salient; a high-ranked hand-plus-grape box can remain unsuitable even when another proposal exists. Area regularization alone does not resolve those distinctions. The next trainable version needs reviewed candidate-level examples of suitable tight boxes versus oversized/context boxes, plus separate video-level `none` and `invalid_candidate` supervision. Keep the complete video as the split unit and reserve a fresh video group after training.

## Reproduce

From the project `work/` directory:

```sh
<EARLY_PROJECT_ROOT>/.venv/bin/python day9_model_v2.py
```

This reads the frozen day-9 baseline diagnostics and writes `case_results.csv` and `ranked_candidates.csv` here. It does not train on or modify the four source videos.
