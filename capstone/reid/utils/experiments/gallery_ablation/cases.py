"""Render representative success / failure cases: rows = arms, columns = before gap / at return."""

import csv
from pathlib import Path
import cv2
import numpy as np
from pycocotools import mask as mask_utils

from utils.tracking.common import ROOT
from . import events as ev


def _color(identity):
    rng = np.random.default_rng(int(identity) * 7919 + 13)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def _draw(image, rows, target_rle, focus_id, title):
    canvas = image.copy()
    for identity, rle in rows:
        m = mask_utils.decode(rle).astype(bool)
        color = np.array(_color(identity), dtype=np.uint8)
        canvas[m] = (0.45 * canvas[m] + 0.55 * color).astype(np.uint8)
        ys, xs = np.nonzero(m)
        if len(xs):
            label = f'ID {identity}'
            x, y = int(xs.min()), max(14, int(ys.min()) - 4)
            thick = 2 if identity == focus_id else 1
            cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), thick, cv2.LINE_AA)
    if target_rle is not None:
        m = mask_utils.decode(target_rle).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (0, 255, 255), 2)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(canvas, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def _panel(source, predictions, case, arms, out):
    seq, gt = case['seq'], int(case['gt'])
    truth = ev.read_mots(source / 'instances_txt' / f'{seq}.txt', car_only=True)
    before, after = int(case['last_frame']), int(case['return_frame'])
    show_after = after + 5  # McByte export IDs are finalized after the reconnection window
    grid = []
    for arm in arms:
        path = predictions(arm, case)
        predicted = ev.read_mots(path)
        row = []
        for frame, label in [(before, 'last seen'), (show_after, 'after return')]:
            image = cv2.imread(str(source / 'training/image_02' / seq / f'{frame:06d}.png'))
            target = next((rle for i, rle in truth.get(frame, []) if i == gt), None)
            matches = ev.match(truth, {frame: predicted.get(frame, [])}, .5).get(frame, {})
            focus = matches.get(gt)
            row.append(_draw(image, predicted.get(frame, []), target, focus,
                             f'{arm} | seq {seq} frame {frame} ({label}) | target outlined yellow, ID {focus}'))
        grid.append(np.hstack(row))
    figure = np.vstack(grid)
    figure = cv2.resize(figure, None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), figure, [cv2.IMWRITE_JPEG_QUALITY, 88])


def _read(path):
    with open(path) as file:
        return list(csv.DictReader(file))


def render(config, teacher):
    metrics = ROOT / config['metrics']
    figures = ROOT / config['report_figures']
    source = ROOT / teacher['data']['kitti_root']
    root = ROOT / config['predictions']
    arms = list(config['arms'])
    k = config['cases']['per_category']
    selected = []

    blackout = _read(metrics / 'blackout.csv')
    by_target = {}
    for r in blackout:
        by_target.setdefault((r['seq'], r['gt'], r['start']), {})[r['arm']] = r
    pairs = sorted(by_target.items())
    categories = {
        'blackout_success': [v['gallery'] for _, v in pairs if v['gallery']['outcome'] == 'correct' and v['no_gallery']['outcome'] == 'new_id'],
        'blackout_wrong_id': [v['gallery'] for _, v in pairs if v['gallery']['outcome'] == 'wrong_id'],
        'blackout_missed': [v['gallery'] for _, v in pairs if v['gallery']['outcome'] == 'new_id'],
    }
    natural = _read(metrics / 'natural_returns.csv')
    keyed = {}
    for e in natural:
        keyed.setdefault((e['seq'], e['gt'], e['last_frame'], e['return_frame']), {})[e['arm']] = e
    longs = sorted((v for v in keyed.values() if len(v) == 2 and v['gallery']['long'] == 'True'),
                   key=lambda v: -int(v['gallery']['gap']))
    categories['natural_long_success'] = [v['gallery'] for v in longs if v['gallery']['outcome'] == 'correct' and v['no_gallery']['outcome'] != 'correct']
    categories['natural_long_wrong_id'] = [v['gallery'] for v in longs if v['gallery']['outcome'] == 'wrong_id']
    categories['natural_long_missed'] = [v['gallery'] for v in longs if v['gallery']['outcome'] == 'new_id']

    def locate(arm, case):
        if 'stop' in case:
            return root / 'blackout' / arm / f'{case["seq"]}_{case["gt"]}_{case["start"]}.txt'
        return root / 'natural' / arm / 'data' / f'{case["seq"]}.txt'

    index = ['category,seq,gt,last_frame,return_frame,gap,gallery_outcome,figure']
    for category, cases in categories.items():
        for n, case in enumerate(cases[:k]):
            out = figures / f'{category}_{n + 1}.jpg'
            _panel(source, locate, case, arms, out)
            index.append(f'{category},{case["seq"]},{case["gt"]},{case["last_frame"]},{case["return_frame"]},'
                         f'{case["gap"]},{case["outcome"]},{out.relative_to(ROOT)}')
            selected.append(out)
        print(f'{category}: {len(cases)} available, rendered {min(k, len(cases))}', flush=True)
    (metrics / 'cases.csv').write_text('\n'.join(index) + '\n')
    return selected
