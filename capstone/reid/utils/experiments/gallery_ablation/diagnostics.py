"""Why did the gallery miss? Appearance drift of each blackout target, from the cache alone.

For each controlled target: mean L2-normalized embedding of the detections matching the
GT target (mask IoU >= 0.5) in the 10 frames before the blackout, versus the first 10
frames after it. Also the target's mean mask area before/after (scale change).
"""

import csv
import numpy as np
import yaml
from pycocotools import mask as mask_utils

from utils.tracking.common import ROOT, load
from . import events as ev
from .command import settings, sequence_inputs


def _embeddings(records, truth, gt, frames):
    feats, areas = [], []
    for f in frames:
        target = next((rle for i, rle in truth.get(f, []) if i == gt), None)
        if target is None or f >= len(records):
            continue
        record = load(records[f])
        if not record['rles']:
            continue
        iou = np.asarray(mask_utils.iou(record['rles'], [target], [0]))[:, 0]
        best = int(iou.argmax())
        if iou[best] >= .5:
            e = record['embeddings'][best].numpy()
            feats.append(e / np.linalg.norm(e))
            areas.append(float(mask_utils.area(target)))
    if not feats:
        return None, None, 0
    m = np.mean(feats, axis=0)
    return m / np.linalg.norm(m), float(np.mean(areas)), len(feats)


def main():
    config, _, teacher = settings()
    metrics = ROOT / config['metrics']
    source = ROOT / teacher['data']['kitti_root']
    rows = [r for r in csv.DictReader(open(metrics / 'blackout.csv')) if r['arm'] == 'gallery'
            and r['outcome'] in ('correct', 'new_id', 'wrong_id')]
    out = []
    cache = {}
    for r in rows:
        seq, gt, start, end = r['seq'], int(r['gt']), int(r['start']), int(r['end'])
        if seq not in cache:
            frames, records, truth_path = sequence_inputs(config, teacher, int(seq))
            cache[seq] = (records, ev.read_mots(truth_path, car_only=True))
        records, truth = cache[seq]
        before, area_b, nb = _embeddings(records, truth, gt, range(start - 10, start))
        after, area_a, na = _embeddings(records, truth, gt, range(end, end + 10))
        sim = float(before @ after) if before is not None and after is not None else None
        out.append(dict(seq=seq, gt=gt, start=start, outcome=r['outcome'], self_similarity=sim,
                        area_ratio=(area_a / area_b) if area_b and area_a else None, n_before=nb, n_after=na))
    with open(metrics / 'blackout_drift.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    summary = {}
    for outcome in ('correct', 'new_id', 'wrong_id'):
        sims = [o['self_similarity'] for o in out if o['outcome'] == outcome and o['self_similarity'] is not None]
        ratios = [o['area_ratio'] for o in out if o['outcome'] == outcome and o['area_ratio'] is not None]
        summary[outcome] = dict(n=len(sims), median_self_similarity=float(np.median(sims)) if sims else None,
                                below_threshold=int(sum(s < .7 for s in sims)),
                                median_area_ratio=float(np.median(ratios)) if ratios else None)
    (metrics / 'blackout_drift.yaml').write_text(yaml.safe_dump(summary, sort_keys=False))
    print(yaml.safe_dump(summary, sort_keys=False))


if __name__ == '__main__':
    main()
