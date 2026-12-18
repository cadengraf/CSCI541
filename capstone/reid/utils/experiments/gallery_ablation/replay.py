"""Replay the fixed segmentation/ReID cache through McByte++ with or without the gallery."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import numpy as np
import torch
from pycocotools import mask as mask_utils
import cv2

from utils.tracking.common import load, decode
from utils.tracking.mcbyte import McByte


class GalleryLog:
    """Wraps McByte++ reconnection to record every gallery decision it makes."""

    def __init__(self, tracker):
        self.tracker, self.events, self.frame = tracker, [], 0
        original = tracker.try_reconnect_new_tracks

        def wrapped():
            bank = {eid: info['feat'].copy() for eid, info in tracker.reid_identity_bank.items()}
            before = {t.track_id: t.export_id for t in tracker.tracked_stracks}
            original()
            for t in tracker.tracked_stracks:
                if t.track_id in before and t.export_id != before[t.track_id] and t.export_id in bank:
                    sims = {eid: float(np.dot(t.reid_feat_avg, feat)) for eid, feat in bank.items()}
                    ranked = sorted(sims.values(), reverse=True)
                    self.events.append(dict(frame=self.frame, track_id=int(t.track_id), export_id=int(t.export_id),
                                            similarity=sims[t.export_id], bank_size=len(bank),
                                            runner_up=ranked[1] if len(ranked) > 1 else None))
        tracker.try_reconnect_new_tracks = wrapped


def target_drop(record, target_rle, spec):
    """Indices of cached detections that belong to the hidden target."""
    if target_rle is None or not record['rles']:
        return set()
    iou = np.asarray(mask_utils.iou(record['rles'], [target_rle], [0]))[:, 0]
    area = mask_utils.area(record['rles']).astype(float)
    target = float(mask_utils.area(target_rle))
    inter = iou * (area + target) / (1 + iou)
    inside = np.divide(inter, area, out=np.zeros_like(inter), where=area > 0)
    return {int(i) for i in np.flatnonzero((iou >= spec['drop_iou']) | (inside >= spec['drop_inside']))}


def run(tracking_settings, arm_overrides, frames, records, min_mask_pixels, hidden=None, stop=None, drop_spec=None,
        progress=None):
    """Return per-frame [(internal_id, export_id, rle)], gallery log, and dropped counts.

    hidden: {frame: target_rle} detections to withhold (controlled blackout only).
    progress: optional callback(done, total), called every 25 frames and at the end.
    """
    settings = deepcopy(tracking_settings)
    settings['mcbyte'].update(arm_overrides)
    with redirect_stdout(io.StringIO()):
        tracker = McByte(settings, frames, propagation=False)
    # Upstream track IDs come from a process-global counter; reset it so every replay
    # is deterministic and both arms number their tracks identically.
    import sys
    sys.modules['yolox.tracker.basetrack'].BaseTrack._count = 0
    log = GalleryLog(tracker.tracker)
    rows, dropped = [], 0
    count = len(frames) if stop is None else min(stop, len(frames))
    for frame in range(count):
        image = cv2.imread(str(frames[frame]))
        if image is None:
            raise FileNotFoundError(frames[frame])
        record = load(records[frame])
        prediction = decode(record)
        if hidden and frame in hidden:
            remove = target_drop(record, hidden[frame], drop_spec)
            keep = torch.tensor([i for i in range(len(record['rles'])) if i not in remove], dtype=torch.long)
            prediction = {key: value[keep] for key, value in prediction.items()}
            dropped += len(remove)
        log.frame = frame + 1
        with redirect_stdout(io.StringIO()):
            indices, identities = tracker.update(prediction, image, frame)
        occupied = torch.zeros(image.shape[:2], dtype=torch.bool)
        frame_rows = []
        for position in sorted(range(len(indices)), key=lambda p: -float(prediction['scores'][indices[p]])):
            mask = prediction['masks'][indices[position], 0].bool() & ~occupied
            if mask.sum() < min_mask_pixels:
                continue
            occupied |= mask
            frame_rows.append((identities[position], mask_utils.encode(mask.numpy().astype('uint8', order='F'))))
        rows.append(frame_rows)
        if progress and ((frame + 1) % 25 == 0 or frame + 1 == count):
            progress(frame + 1, count)
    exported = []
    for frame_rows in rows:
        out, seen = [], set()
        for internal, rle in frame_rows:
            export = tracker.final_identity(internal)
            if export in seen:
                raise RuntimeError('Duplicate exported identity in one frame')
            seen.add(export)
            out.append((int(internal), int(export), rle))
        exported.append(out)
    return exported, log.events, dropped


def write(rows, path, internal=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial')
    with temporary.open('w') as file:
        for frame, frame_rows in enumerate(rows):
            for inner, export, rle in frame_rows:
                height, width = rle['size']
                file.write(f'{frame} {inner if internal else export} 1 {height} {width} {rle["counts"].decode("ascii")}\n')
    temporary.replace(path)
