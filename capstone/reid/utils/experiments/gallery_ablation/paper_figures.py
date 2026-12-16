"""Figures sized for the IEEE two-column final report (docs/figures/gallery_ablation/paper_*)."""

import csv
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from pycocotools import mask as mask_utils
import yaml

from utils.tracking.common import ROOT
from . import events as ev
from .cases import _color

OUT = ROOT / 'docs/figures/gallery_ablation'
BLUE, ORANGE, TEXT, MUTED, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 8})


def _style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=7)
    ax.grid(axis='x', color=GRID, linewidth=.6)
    ax.set_axisbelow(True)


def pipeline():
    fig, ax = plt.subplots(figsize=(3.5, 2.3), dpi=300)
    ax.set_xlim(-0.05, 10.05); ax.set_ylim(-0.12, 6.62); ax.axis('off')

    def box(x, y, w, h, text, fill='#f3f6fb', edge='#8aa4c8', bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05,rounding_size=0.15', fc=fill, ec=edge, lw=.8))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=6.6, color=TEXT,
                fontweight='bold' if bold else 'normal', linespacing=1.15)

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=.8, color=MUTED, mutation_scale=7))

    box(0.1, 5.2, 2.0, 1.0, 'Video frame')
    box(2.7, 4.9, 7.2, 1.6, 'Shared ViT-L network (trained once, frozen here)\nCo-DINO boxes  ·  RefineMask masks\n256-D ReID embedding per instance')
    arrow(2.1, 5.7, 2.7, 5.7)
    box(2.7, 3.3, 7.2, 1.2, 'McByte++ local association\nKalman + camera-motion compensation, 15-frame buffer')
    arrow(6.3, 4.9, 6.3, 4.5)
    box(0.1, 1.2, 4.3, 1.6, 'Lost-object gallery\nmean embedding of every\ndeleted track (no expiry)', fill='#fff1e8', edge=ORANGE, bold=False)
    box(5.4, 1.2, 4.5, 1.6, 'New track (age ≤ 10 frames):\nmutual-NN cosine ≥ τ\n→ inherit stored ID', fill='#fff1e8', edge=ORANGE)
    arrow(4.0, 3.3, 2.6, 2.8)
    ax.text(2.2, 3.05, 'deleted', fontsize=6, color=MUTED, ha='right')
    arrow(4.4, 2.0, 5.4, 2.0)
    arrow(7.6, 3.3, 7.6, 2.8)
    box(2.7, 0.0, 7.2, 0.8, 'Exported masks + IDs  (ablation switch: gallery on / off)', fill='#ffffff')
    arrow(7.6, 1.2, 7.6, 0.8)
    fig.tight_layout(pad=.1)
    fig.savefig(OUT / 'paper_pipeline.png'); plt.close(fig)


def tradeoff():
    s = yaml.safe_load(open(ROOT / 'metrics/gallery_sensitivity/summary.yaml'))
    arms = list(s['arms'])
    labels = ['No gallery' if a == 'no_gallery' else f'Gallery τ={int(a[-3:]) / 100:.2f}' for a in arms]
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.9), dpi=300, sharex=True)
    for ax, key, color, title in [(axes[0], 'rec', BLUE, '(a) Correct ID recovery rate, controlled blackout (%)'),
                                  (axes[1], 'wrong', ORANGE, '(b) Incorrect reassociation rate, natural gaps ≥16 frames (%)')]:
        for i, arm in enumerate(arms):
            a = s['arms'][arm]
            if key == 'rec':
                b = a['blackout']; v = 100 * b['recovery_rate']; t = f"{v:.1f}  ({b['correct']}/{b['events']})"
            else:
                c = a['natural_reassociation']['long']
                v = 100 * c['incorrect_rate'] if c['scored'] else 0
                t = f"{v:.1f}  ({c['incorrect']}/{c['scored']})" if c['scored'] else 'n/a (no claims)'
            ax.barh(i, v, color=color, height=.6)
            ax.text(v + 1.5, i, t, va='center', fontsize=7, color=TEXT)
        ax.set_yticks(range(len(arms)), labels, fontsize=7, color=TEXT)
        ax.invert_yaxis(); ax.set_xlim(0, 100)
        ax.set_title(title, fontsize=7.5, loc='left', color=TEXT)
        _style(ax)
    axes[1].set_xlabel('Rate (%)', fontsize=7, color=TEXT)
    fig.tight_layout(pad=.2)
    fig.savefig(OUT / 'paper_tradeoff.png'); plt.close(fig)


def similarity():
    rows = [r for r in csv.DictReader(open(ROOT / 'metrics/gallery_ablation/gallery_decisions.csv'))
            if r['status'] in ('correct', 'incorrect')]
    fig, ax = plt.subplots(figsize=(3.5, 1.45), dpi=300)
    for y, (status, color, label) in enumerate([('incorrect', ORANGE, 'Incorrect'), ('correct', BLUE, 'Correct')]):
        values = [float(r['similarity']) for r in rows if r['status'] == status]
        jitter = [y + ((i * 37) % 11 - 5) * .03 for i in range(len(values))]
        ax.scatter(values, jitter, s=16, color=color, edgecolor='white', linewidth=.8, zorder=3)
        ax.text(.692, y, f'{label} (n={len(values)})', ha='right', va='center', fontsize=7, color=TEXT)
    ax.axvline(.7, color=MUTED, ls='--', lw=.7)
    ax.text(.703, 1.55, 'τ = 0.70', fontsize=6.5, color=MUTED, va='top')
    ax.set_yticks([]); ax.set_ylim(-.55, 1.6); ax.set_xlim(.6, 1.0)
    ax.set_xlabel('Cosine similarity of accepted gallery match (unitless)', fontsize=7, color=TEXT)
    _style(ax); ax.spines['left'].set_visible(False)
    fig.tight_layout(pad=.2)
    fig.savefig(OUT / 'paper_similarity.png'); plt.close(fig)


def _crop_box(rles, shape, aspect=2.0, pad=60):
    ys, xs = [], []
    for r in rles:
        m = mask_utils.decode(r)
        yy, xx = np.nonzero(m)
        if len(xx):
            ys += [yy.min(), yy.max()]; xs += [xx.min(), xx.max()]
    h, w = shape
    x0, x1, y0, y1 = max(0, min(xs) - pad), min(w, max(xs) + pad), max(0, min(ys) - pad), min(h, max(ys) + pad)
    cw, ch = x1 - x0, y1 - y0
    if cw / ch < aspect:
        grow = int(ch * aspect - cw); x0 = max(0, x0 - grow // 2); x1 = min(w, x0 + int(ch * aspect))
    else:
        grow = int(cw / aspect - ch); y0 = max(0, y0 - grow // 2); y1 = min(h, y0 + int(cw / aspect))
    return x0, y0, x1, y1


def _render(image, rows, target, focus):
    canvas = image.copy()
    for identity, rle in rows:
        m = mask_utils.decode(rle).astype(bool)
        canvas[m] = (0.45 * canvas[m] + 0.55 * np.array(_color(identity), dtype=np.uint8)).astype(np.uint8)
    if target is not None:
        contours, _ = cv2.findContours(mask_utils.decode(target).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (0, 255, 255), 2)
    return canvas


def cases():
    teacher = yaml.safe_load(open(ROOT / 'configs/teacher.yaml'))
    source = ROOT / teacher['data']['kitti_root']
    chosen = [('Success', '0002', 1015, 102), ('Wrong ID', '0007', 1041, 415), ('Missed', '0002', 1001, 39)]
    blackout = {(r['seq'], r['gt'], r['start'], r['arm']): r for r in csv.DictReader(open(ROOT / 'metrics/gallery_ablation/blackout.csv'))}
    fig, axes = plt.subplots(3, 3, figsize=(7.16, 4.0), dpi=300)
    for row, (name, seq, gt, start) in enumerate(chosen):
        info = blackout[(seq, str(gt), str(start), 'gallery')]
        before, after = int(info['last_frame']), int(info['return_frame']) + 5
        truth = ev.read_mots(source / 'instances_txt' / f'{seq}.txt', car_only=True)
        targets = [rle for f in (before, after) for i, rle in truth.get(f, []) if i == gt]
        panels = []
        for arm, frame in [('no_gallery', before), ('no_gallery', after), ('gallery', after)]:
            path = ROOT / 'data/gallery_ablation/blackout' / arm / f'{seq}_{gt}_{start}.txt'
            pred = ev.read_mots(path)
            image = cv2.imread(str(source / 'training/image_02' / seq / f'{frame:06d}.png'))
            target = next((r for i, r in truth.get(frame, []) if i == gt), None)
            focus = ev.match(truth, {frame: pred.get(frame, [])}, .5).get(frame, {}).get(gt)
            panels.append((_render(image, pred.get(frame, []), target, focus), focus, frame, arm))
        x0, y0, x1, y1 = _crop_box(targets, panels[0][0].shape[:2])
        for col, (img, focus, frame, arm) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(MUTED); sp.set_linewidth(.5)
            head = ['Last seen (both arms)', 'After return: no gallery', 'After return: gallery'][col]
            ax.set_title(f'{head}\nframe {frame}, target ID = {focus}', fontsize=6.5, color=TEXT, pad=2)
        axes[row, 0].set_ylabel(f'{name}\nseq {seq}, car {gt}', fontsize=7, color=TEXT)
    fig.tight_layout(pad=.3, h_pad=.4, w_pad=.3)
    fig.savefig(OUT / 'paper_cases.jpg', pil_kwargs={'quality': 90}); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline(); tradeoff(); similarity(); cases()


if __name__ == '__main__':
    main()
