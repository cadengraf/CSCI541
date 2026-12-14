"""Static report figures from generated metric CSV/YAML (no tracking reruns)."""

import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml

from utils.tracking.common import ROOT

BLUE, ORANGE = '#257de0', '#f47230'   # validated categorical slots 1-2
TEXT, MUTED, GRID = '#191919', '#666666', '#e6e6e6'


def _style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis='x', color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def similarity(decisions_csv, out):
    rows = [r for r in csv.DictReader(open(decisions_csv)) if r['status'] in ('correct', 'incorrect')]
    fig, ax = plt.subplots(figsize=(6.4, 2.4), dpi=200)
    for y, (status, color, label) in enumerate([('incorrect', ORANGE, 'Incorrect'), ('correct', BLUE, 'Correct')]):
        values = [float(r['similarity']) for r in rows if r['status'] == status]
        jitter = [y + ((i * 37) % 11 - 5) * .025 for i in range(len(values))]
        ax.scatter(values, jitter, s=42, color=color, edgecolor='white', linewidth=1.5, zorder=3)
        ax.text(.695, y, f'{label} (n={len(values)})', ha='right', va='center', color=TEXT, fontsize=9)
    ax.axvline(.7, color=MUTED, linestyle='--', linewidth=1)
    ax.text(.702, 1.45, 'acceptance threshold 0.70', color=MUTED, fontsize=8, va='top')
    ax.set_yticks([])
    ax.set_ylim(-.5, 1.5)
    ax.set_xlim(.6, 1.0)
    ax.set_xlabel('Cosine similarity of accepted gallery match', color=TEXT, fontsize=9)
    ax.set_title('Gallery reconnections on natural KITTI MOTS val videos', color=TEXT, fontsize=10, loc='left')
    _style(ax)
    ax.spines['left'].set_visible(False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def tradeoff(summary_yaml, out):
    s = yaml.safe_load(open(summary_yaml))
    arms = list(s['arms'])
    labels, recovery, wrong, rec_text, wrong_text = [], [], [], [], []
    for arm in arms:
        a = s['arms'][arm]
        labels.append('no gallery' if arm == 'no_gallery' else f'gallery, τ={int(arm[-3:]) / 100:.2f}')
        b = a['blackout']
        recovery.append(100 * b['recovery_rate'])
        rec_text.append(f"{100 * b['recovery_rate']:.0f}%  ({b['correct']}/{b['events']})")
        c = a['natural_reassociation']['long']
        wrong.append(100 * c['incorrect_rate'] if c['scored'] else 0)
        wrong_text.append(f"{100 * c['incorrect_rate']:.0f}%  ({c['incorrect']}/{c['scored']})" if c['scored'] else 'n/a (no long-gap claims)')
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.6), dpi=200, sharey=True)
    for ax, values, texts, color, title in [
            (axes[0], recovery, rec_text, BLUE, 'Correct ID recovery\n(controlled 25-frame blackout)'),
            (axes[1], wrong, wrong_text, ORANGE, 'Incorrect reassociation\n(natural, gap ≥ 16 frames)')]:
        ax.barh(range(len(labels)), values, color=color, height=.55)
        for i, (v, t) in enumerate(zip(values, texts)):
            ax.text(v + 1.5, i, t, va='center', color=TEXT, fontsize=9)
        ax.set_xlim(0, 105)
        ax.set_title(title, color=TEXT, fontsize=9.5, loc='left')
        ax.invert_yaxis()
        _style(ax)
    axes[0].set_yticks(range(len(labels)), labels, color=TEXT, fontsize=9)
    fig.text(.01, .01, 'Thresholds 0.80/0.90 are post-hoc and evaluated on the same validation videos.', color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def main():
    figures = ROOT / 'docs/figures/gallery_ablation'
    figures.mkdir(parents=True, exist_ok=True)
    similarity(ROOT / 'metrics/gallery_ablation/gallery_decisions.csv', figures / 'similarity.png')
    sensitivity = ROOT / 'metrics/gallery_sensitivity/summary.yaml'
    if sensitivity.is_file():
        tradeoff(sensitivity, figures / 'threshold_tradeoff.png')


if __name__ == '__main__':
    main()
