# Does a lost-object gallery help a segmentation-based vehicle tracker recover identities?

**CSCI 541 final project: controlled ablation of a lost-object gallery on KITTI MOTS**

## 1. Question and summary

A tracker that loses an object for longer than its local buffer normally gives it a new ID when it reappears. A **lost-object gallery** stores the appearance embedding of every deleted track. When a new track appears, it is compared against the gallery, and a confident match gets the old ID back. This project measures what the gallery does to identity recovery, with everything else held fixed.

**Result.**

- **Recovery.** With McByte++'s default gallery threshold (cosine ≥ 0.70), the gallery raises correct ID recovery after a controlled 25-frame disappearance from **0% to 38.3%** (23/60). Every one of the 23 paired differences favours the gallery (exact McNemar p = 2.4 × 10⁻⁷).
- **Errors.** The gallery also makes many wrong reconnections on natural video. **66.7%** (10/15) of its long-gap reassociations attach an ID to the wrong car, and 14 of its 20 scored reconnection decisions are wrong.
- **Net effect.** At the default threshold the gallery lowers HOTA (80.02 → 79.55) and IDF1 (89.03 → 88.79).
- **Threshold tradeoff.** A post-hoc sweep shows a clear tradeoff. At τ = 0.90 the gallery makes no wrong long-gap reassociations (0/3) and improves HOTA to 80.63 and IDF1 to 90.29, but recovers only 13.3% of controlled disappearances.
- **Why recoveries fail.** Most missed recoveries coincide with appearance drift and a large change in scale. Cars that come much closer to the camera, or fall far behind it, during the gap no longer resemble their stored embedding.

## 2. Pipeline (implementation)

| Stage | Component | Notes |
|---|---|---|
| Instance segmentation | Co-DINO ViT-L detector + RefineMask head (pretrained on COCO), fine-tuned on KITTI MOTS **training** sequences | Masks and boxes for vehicles. Frozen for this project. |
| Appearance features | 256-D ReID branch on the same backbone, trained with identity supervision | One L2-normalized embedding per detected instance. Frozen. |
| Online tracker | McByte++ (pinned revision `be1bbc03`) with Kalman filter, staged ByteTrack-style matching and sparse-optical-flow camera-motion compensation | Its person-ReID network is replaced by a lookup that returns the cached vehicle embedding of the matched detection (IoU ≥ 0.95, never borrowed from another detection). |
| **Lost-object gallery** | McByte++ `reid_identity_bank` | A track unmatched for more than 15 frames (`track_buffer` 45 × 10/30 fps) is deleted. If it has at least one embedding, its running-mean embedding is stored under its ID. A new track at most 10 frames old is compared with every stored identity not currently in use. It inherits the old ID if the match is mutual-nearest-neighbour with cosine ≥ τ. Entries never expire; one is removed when it is reclaimed. |

Detection, segmentation and embedding were computed once per frame and cached (`data/tracking/teacher_cache`). Both experimental arms therefore see **bit-identical detections, masks and embeddings**.

Code: `utils/experiments/gallery_ablation/` (replay, metrics, diagnostics, figures, case rendering) and `configs/gallery_ablation.yaml`.

## 3. Controlled comparison

**Data.** All 9 sequences of the conventional KITTI MOTS validation split (0002, 0006, 0007, 0008, 0010, 0013, 0014, 0016, 0018), 2,981 frames, car class. No validation frame was used to train the segmentation or ReID model.

**Arms.** `no_gallery` and `gallery` differ in exactly one setting, `reid_reconnect_enabled`. Every other tracker parameter comes from the shared `configs/tracking.yaml`. The threshold τ = 0.70 is McByte++'s upstream default and was fixed before any result was seen.

**Verified control.** The gallery only rewrites the *exported* ID of a track; association, the Kalman filter and track lifetimes never read it. The evaluation checks this directly. The internal track files of the two arms are **byte-identical on all 9 sequences**, so every difference in the results is caused by the gallery's relabelling.

One fix was needed to get there. McByte++ allocates track IDs from a process-global counter, so the counter is reset at the start of every replay. Without this, IDs depend on which worker process ran which job.

**Scenarios.**

1. **Natural.** Full validation videos. Cars disappear through occlusion, detector misses, or leaving and re-entering the view.
2. **Controlled blackout.** Natural long returns are rare in KITTI because the ego car usually drives past and never sees a car again (only 5 natural returns have a gap ≥ 16 frames). To get enough events, one target car's detections are withheld for **25 frames**, longer than the 15-frame local buffer, so the tracker must delete the track. The images and all other cars are left untouched.
   - Targets are chosen **from ground-truth annotation coverage only**: the window starts at the car's 15th annotated frame, and at least 10 annotated frames must follow within 30 frames of the window's end. A long track can contribute more windows, each with a fresh 15-frame re-enrollment.
   - Each target is a separate replay from frame 0, which yields 72 targets.
   - The rule is in `select_targets` and the frozen list is in `gallery_ablation_results/ablation/blackout_targets.yaml`.

## 4. Metrics

Predicted and ground-truth masks are matched one-to-one per frame (Hungarian assignment, mask IoU ≥ 0.5).

- **Correct ID recovery rate (object-centric).** A *return event* is a ground-truth car that was matched, then unmatched for at least 2 frames, then matched again. The *expected* ID is the one it carried just before the gap. The outcome at its first matched frame after the gap is:
  - **correct**: same ID
  - **wrong ID**: an ID previously worn by a different car
  - **new ID**: fragmentation, i.e. a missed recovery

  Recovery rate = correct / events. "Long" events have a gap of at least 16 frames, beyond the local buffer.
- **Incorrect reassociation rate (ID-centric).** A *reassociation claim* is a predicted ID that disappears from the output for at least 2 frames and then reappears. A claim is incorrect when the ground-truth car under that ID before the gap differs from the one after it. Claims where either side covers no ground-truth car are reported as unscored. Rate = incorrect / (correct + incorrect).

  This captures errors that return events cannot, for example a departed car's ID being given to a newly appearing car.
- **Gallery decision audit.** Every reconnection the gallery makes is logged (similarity, runner-up similarity, bank size). It is scored by comparing the majority ground-truth car of the stored identity's last tracklet with that of the new tracklet.
- **Standard MOTS metrics.** HOTA, AssA, IDF1, IDSW and sMOTSA from the pinned official TrackEval (KITTI MOTS, car).
- **Uncertainty.** Wilson 95% intervals for every rate. Exact McNemar test on the paired blackout outcomes.

## 5. Results (τ = 0.70, the pre-registered comparison)

**Standard metrics.**

| Arm | HOTA | AssA | IDF1 | IDSW | sMOTSA |
|---|---|---|---|---|---|
| no_gallery | **80.02** | **82.84** | **89.03** | 24 | 77.44 |
| gallery | 79.55 | 81.85 | 88.79 | **19** | **77.51** |

**Controlled blackout (72 targets).** 11 targets were never enrolled (not tracked before the window) and 1 was not reacquired, identically in both arms.

| Arm | Scored | Correct | New ID | Wrong ID | **Correct ID recovery rate** [95% CI] | Target's old ID taken by another car |
|---|---|---|---|---|---|---|
| no_gallery | 60 | 0 | 55 | 5 | **0.0%** [0.0, 6.0] | 5 |
| gallery | 60 | 23 | 31 | 6 | **38.3%** [27.1, 51.0] | 7 |

Paired: 23 targets were recovered only with the gallery and 0 only without it; exact McNemar p = 2.4 × 10⁻⁷.

**Natural videos.**

| Arm | Return events (all / long) | Correct ID recovery, all | Correct ID recovery, long | **Incorrect reassociation, all** | **Incorrect reassociation, long** |
|---|---|---|---|---|---|
| no_gallery | 41 / 5 | 65.9% (27/41) [50.5, 78.4] | 20.0% (1/5) | 11.1% (3/27) [3.9, 28.1] | n/a (0 claims) |
| gallery | 41 / 5 | 78.0% (32/41) [63.3, 88.0] | 80.0% (4/5) | 34.0% (16/47) [22.2, 48.3] | **66.7% (10/15)** [41.7, 84.8] |

Gallery decision audit (natural): 23 reconnections; **6 correct, 14 incorrect**, 3 unscored.

![similarity](figures/gallery_ablation/similarity.png)

## 6. Threshold sensitivity (post-hoc, exploratory)

These extra thresholds were added **after** seeing the result above and are evaluated on the **same** validation videos. They describe the tradeoff; they are not a held-out operating point. The τ = 0.70 and no-gallery rows reproduce the primary run exactly.

| Arm | HOTA | IDF1 | Blackout recovery | Natural long-gap incorrect reassociation | Gallery decisions correct / incorrect |
|---|---|---|---|---|---|
| no_gallery | 80.02 | 89.03 | 0.0% (0/60) | n/a | – |
| τ = 0.70 | 79.55 | 88.79 | 38.3% (23/60) | 66.7% (10/15) | 6 / 14 |
| τ = 0.80 | 80.36 | 90.21 | 23.3% (14/60) | 33.3% (2/6) | 4 / 4 |
| τ = 0.90 | **80.63** | **90.29** | 13.3% (8/60) | 0.0% (0/3) | 4 / 0 |

In the blackout scenario, all three thresholds recover significantly more targets than no gallery (McNemar p = 2.4 × 10⁻⁷, 1.2 × 10⁻⁴ and 7.8 × 10⁻³), and none ever loses a recovery the baseline made.

![tradeoff](figures/gallery_ablation/threshold_tradeoff.png)

## 7. Analysis

**Why the gallery helps.** Without a gallery, recovery after the local buffer expires is impossible by construction: 0 of 60 blackout targets got their ID back. With a gallery, recovery succeeds when the car looks the same after the gap. The 23 successful recoveries have a median cosine of **0.90** between the target's own pre- and post-gap embeddings, and a median mask-area ratio of **1.05×** (the car stayed about the same size). Examples are `blackout_success_*.jpg` in sequence 0002.

**Why it misses.** The 31 missed recoveries have a median self-similarity of **0.57**, and 21 of 31 fall below τ = 0.70. Their median area ratio is **3.7×**. In KITTI the camera is mounted on a moving car, so during a 2.5 s gap a car is often approached (it grows several-fold) or left behind (it shrinks to a few pixels; `blackout_missed_3.jpg`, area ratio 0.01). The ReID embedding is not scale-invariant enough to bridge that change, which is a limitation of the appearance model rather than of the gallery logic.

The other 10 misses kept self-similarity above τ, for example `blackout_missed_2.jpg` (0.73). In one of them another track had already taken the stored ID, in three the gallery made a different reconnection during the return window, and in six no reconnection was logged. Possible reasons include McByte++'s 10-frame reconnection window, mutual-nearest-neighbour exclusivity, the feature-update gates (border, size, score), and the gallery comparing sparser track means than this diagnostic. We did not trace each case.

**Why it makes wrong reassociations.** Most incorrect natural reconnections were accepted at cosine 0.70–0.75 (11 of 14), and for 7 of the 14 the runner-up was less than 0.1 lower. Correct ones span 0.71 to 0.97 (see the similarity figure). Two properties of KITTI driving make this costly:

1. Most cars that leave the view never return. The bank therefore fills with departed identities and offers many plausible-looking but wrong candidates.
2. Many cars share model and colour.

A newly appearing car that resembles any departed one inherits its ID. Return-event metrics barely register this, since wrong ID goes only from 4 to 6, because the new car has no earlier identity to recover. ID-centric metrics do: incorrect reassociation rises from 11.1% to 34.0%, and HOTA, AssA and IDF1 drop. `blackout_wrong_id_2.jpg` shows the pattern: a distant car approaches during the blackout (area ratio 12.8×) and is assigned ID 4, a car last seen far earlier.

**Tradeoff.** Raising τ removes low-margin false reconnections faster than true ones. At τ = 0.90 every scored gallery decision on natural video was correct and the global metrics improved over no gallery. That cost about two thirds of the controlled recoveries. No single threshold here gives both high recovery and low error, which points to better features (scale and viewpoint robustness), margin- or ratio-based acceptance, or expiring gallery entries as next steps.

**Answer to the question.** The gallery reliably converts long disappearances from guaranteed ID loss into partial recovery. At its default setting on driving video, however, its false reassociations outweigh the benefit on standard tracking metrics. A conservative threshold gives a net gain, but that threshold was found post hoc on the same data.

## 8. Representative cases

Each figure shows rows `no_gallery` / `gallery` and columns last-seen frame / 5 frames after return. The yellow outline is the ground-truth target; the bold label is the ID on the target. All are in `docs/figures/gallery_ablation/`; the index is `gallery_ablation_results/ablation/cases.csv`.

| Figure | What happens |
|---|---|
| `blackout_success_1.jpg` (seq 0002, car 1015) | Small car at a distant intersection. No gallery: ID 17 → 22. Gallery: ID 17 restored. Self-similarity 0.78, scale unchanged. |
| `blackout_success_2/3.jpg` (0002) | Same scene, cars 1016 and 1017. Self-similarity 0.95 and 0.96. |
| `natural_long_success_1.jpg` (0016, car 1003) | Natural 123-frame gap in which a distant car stays annotated but is not detected. The gallery restores ID 4; without it the car becomes ID 11. |
| `blackout_wrong_id_2.jpg` (0007, car 1041) | Car grows 12.8× during the blackout and is matched to a long-gone car (ID 4). |
| `blackout_wrong_id_1/3.jpg` (0002, 0008) | Returning car takes another car's ID (self-similarity 0.42 / 0.45). |
| `blackout_missed_1.jpg` (0002, car 1001) | Car grows 5× during the gap; self-similarity 0.49; new ID in both arms. |
| `blackout_missed_3.jpg` (0006, car 1005) | Car shrinks to a few pixels (area ratio 0.01); new ID. |
| `natural_long_missed_1.jpg` (0013) | Natural 20-frame gap not bridged. |

## 9. Limitations

- **Single dataset.** One dataset (KITTI MOTS validation, 9 sequences, car class). Natural long returns are few (5), so natural long-gap rates have wide intervals.
- **Synthetic blackouts.** The blackouts are synthetic detection outages rather than real occlusions. The target remains visible in the image, though only camera-motion compensation reads raw pixels.
- **Post-hoc thresholds.** The sensitivity thresholds were not selected on separate data. A deployment threshold should be chosen on the training sequences.
- **Upstream counter quirk.** McByte++ increments `reid_num_updates` twice per stored feature, so `reid_min_updates: 2` effectively means one embedding. It was left unchanged and applies equally to both arms.
- **Timing.** Timing and edge deployment were out of scope (optional per the project description).

## 10. Reproducing

From `capstone/reid` with the project virtual environment:

```bash
python benchmark.py gallery                    # replays (resumable, under 2 min on 8 CPU workers) + evaluation + case figures
python benchmark.py gallery --config configs/gallery_sensitivity.yaml run
python benchmark.py gallery --config configs/gallery_sensitivity.yaml evaluate
python -m utils.experiments.gallery_ablation.diagnostics   # appearance-drift table
python -m utils.experiments.gallery_ablation.figures       # report charts
python -m unittest utils.experiments.gallery_ablation.tests.test_events
```

Inputs:

- KITTI MOTS in `data/kitti_mots`.
- The frozen segmentation and ReID cache in `data/tracking/teacher_cache`, produced once by `python benchmark.py trackers` from the trained Co-DINO checkpoint.
- McByte++ at the pinned revision in `utils/vendor/McBytePlusPlus` (`python benchmark.py trackers-setup`).

Replays run on CPU and are deterministic. Generated tables are copied to `docs/gallery_ablation_results/`.
