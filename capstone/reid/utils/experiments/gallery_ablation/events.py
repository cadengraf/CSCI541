"""Identity-recovery scoring against KITTI MOTS ground truth.

Definitions (all on the car class, masks matched at IoU >= match_iou):

* Return event (object-centric): a GT car matched at frame a, unmatched for
  gap >= minimum_gap_frames, then matched again at frame b. The expected ID is
  the predicted ID at frame a. The outcome at frame b is
    - correct:  the same predicted ID (correct ID recovery)
    - wrong_id: a predicted ID earlier matched to a different GT car
    - new_id:   any other ID (identity fragmented; recovery missed)
  Correct ID recovery rate = correct / events.

* Reassociation claim (ID-centric): a predicted ID absent from the output for
  gap >= minimum_gap_frames that then reappears. It is correct when its last
  matched GT car before the gap equals its first matched GT car after it,
  incorrect when they differ, unscored when either side matches no GT car.
  Incorrect reassociation rate = incorrect / (correct + incorrect).

"long" strata use gap >= long_gap_frames, longer than the local track buffer.
"""

from collections import defaultdict
import math
import numpy as np
from pycocotools import mask as mask_utils
from scipy.optimize import linear_sum_assignment

CAR = 1


def read_mots(path, car_only=False):
    """KITTI MOTS text -> {frame: [(id, rle)]}."""
    frames = defaultdict(list)
    with open(path) as file:
        lines = file.read().splitlines()
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        frame, identity, cls, height, width = map(int, parts[:5])
        if car_only and cls != CAR:
            continue
        frames[frame].append((identity, {'size': [height, width], 'counts': parts[5].encode()}))
    return dict(frames)


def match(truth, predicted, threshold):
    """Per frame {gt_id: pred_id} with one-to-one mask IoU assignment."""
    matches = {}
    for frame in sorted(set(truth) | set(predicted)):
        gts, preds = truth.get(frame, []), predicted.get(frame, [])
        pairs = {}
        if gts and preds:
            iou = np.asarray(mask_utils.iou([p[1] for p in preds], [g[1] for g in gts], [0] * len(gts)))
            rows, cols = linear_sum_assignment(-iou)
            pairs = {gts[c][0]: preds[r][0] for r, c in zip(rows, cols) if iou[r, c] >= threshold}
        matches[frame] = pairs
    return matches


def _owner_history(matches):
    """(pred_id, gt_id) -> first frame that pairing occurs."""
    first = {}
    for frame in sorted(matches):
        for gt, pred in matches[frame].items():
            first.setdefault((pred, gt), frame)
    return first


def return_events(matches, truth, spec, only=None):
    """Object-centric return events; `only` restricts to {gt_id: (start, end)} windows."""
    first = _owner_history(matches)
    tracks = defaultdict(list)
    for frame in sorted(matches):
        for gt, pred in matches[frame].items():
            tracks[gt].append((frame, pred))
    events = []
    for gt, observed in tracks.items():
        for (a, expected), (b, got) in zip(observed, observed[1:]):
            gap = b - a - 1
            if gap < spec['minimum_gap_frames']:
                continue
            if only is not None:
                if gt not in only or not (a < only[gt][0] and b >= only[gt][1]):
                    continue
            if got == expected:
                outcome = 'correct'
            elif any(owner != gt and when < b for (pred, owner), when in first.items() if pred == got):
                outcome = 'wrong_id'
            else:
                outcome = 'new_id'
            annotated = sum(any(i == gt for i, _ in truth.get(f, [])) for f in range(a + 1, b))
            events.append(dict(gt=gt, last_frame=a, return_frame=b, gap=gap, expected=expected,
                               got=got, outcome=outcome, long=gap >= spec['long_gap_frames'],
                               cause='detector_miss' if annotated else 'not_annotated',
                               annotated_gap_frames=annotated))
    return events


def reassociation_claims(matches, predicted, spec):
    """ID-centric reassociation claims after an output gap."""
    present = defaultdict(list)
    for frame in sorted(predicted):
        for pred, _ in predicted[frame]:
            present[pred].append(frame)
    owner = {(frame, pred): gt for frame, pairs in matches.items() for gt, pred in pairs.items()}
    claims = []
    for pred, frames in present.items():
        for index in range(1, len(frames)):
            a, b = frames[index - 1], frames[index]
            gap = b - a - 1
            if gap < spec['minimum_gap_frames']:
                continue
            before = next((owner[(f, pred)] for f in reversed(frames[:index]) if (f, pred) in owner), None)
            run_end = next((frames[j] for j in range(index + 1, len(frames)) if frames[j] - frames[j - 1] - 1 >= spec['minimum_gap_frames']), None)
            after_frames = [f for f in frames[index:] if run_end is None or f < run_end]
            after = next((owner[(f, pred)] for f in after_frames if (f, pred) in owner), None)
            status = 'unscored' if before is None or after is None else ('correct' if before == after else 'incorrect')
            claims.append(dict(pred=pred, last_frame=a, return_frame=b, gap=gap, before_gt=before,
                               after_gt=after, status=status, long=gap >= spec['long_gap_frames']))
    return claims


def wilson(successes, total, z=1.96):
    if total == 0:
        return (math.nan, math.nan)
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize_returns(events):
    total = len(events)
    counts = {key: sum(e['outcome'] == key for e in events) for key in ('correct', 'new_id', 'wrong_id')}
    low, high = wilson(counts['correct'], total)
    return dict(events=total, **counts, recovery_rate=counts['correct'] / total if total else math.nan,
                recovery_ci_low=low, recovery_ci_high=high,
                wrong_id_rate=counts['wrong_id'] / total if total else math.nan)


def summarize_claims(claims):
    counts = {key: sum(c['status'] == key for c in claims) for key in ('correct', 'incorrect', 'unscored')}
    scored = counts['correct'] + counts['incorrect']
    low, high = wilson(counts['incorrect'], scored)
    return dict(claims=len(claims), scored=scored, **counts,
                incorrect_rate=counts['incorrect'] / scored if scored else math.nan,
                incorrect_ci_low=low, incorrect_ci_high=high)


def mcnemar_exact(only_a, only_b):
    """Two-sided exact McNemar p-value on discordant pairs."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)
