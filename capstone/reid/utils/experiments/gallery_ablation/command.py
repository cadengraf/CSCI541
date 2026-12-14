"""Controlled lost-object gallery ablation on KITTI MOTS validation.

    python benchmark.py gallery            # run (resumable) + evaluate + cases
    python benchmark.py gallery run|evaluate|cases
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import yaml

from utils.tracking.common import ROOT, read as tracking_read
from utils.teacher.settings import read as teacher_read
from . import events as ev
from .replay import run as replay, write

CONFIG = ROOT / 'configs/gallery_ablation.yaml'


def settings(path=None):
    config = yaml.safe_load(Path(path or CONFIG).read_text())
    tracking = tracking_read()
    teacher, _ = teacher_read()
    return config, tracking, teacher


def sequence_inputs(config, teacher, seq):
    name = f'{seq:04d}'
    source = ROOT / teacher['data']['kitti_root']
    frames = sorted((source / 'training/image_02' / name).glob('*.png'))
    if not frames or [int(p.stem) for p in frames] != list(range(len(frames))):
        raise ValueError(f'Incomplete frames for {name}')
    records = [ROOT / config['cache'] / name / f'{p.stem}.pt' for p in frames]
    if not all(p.is_file() for p in records):
        raise FileNotFoundError(f'Missing cached segmentation/ReID predictions for {name}')
    truth = source / 'instances_txt' / f'{name}.txt'
    return frames, records, truth


def select_targets(truth_path, length, spec):
    """Blackout targets from GT annotation coverage only (no tracker output)."""
    truth = ev.read_mots(truth_path, car_only=True)
    annotated = {}
    for frame in sorted(truth):
        for identity, rle in truth[frame]:
            annotated.setdefault(identity, []).append(frame)
    targets = []
    enroll = spec['enrollment_annotated_frames']
    for identity, frames in sorted(annotated.items()):
        index = enroll - 1
        while index < len(frames):
            start = frames[index]
            end = start + spec['frames']
            stop = end + spec['return_window_frames']
            if stop > length:
                break
            if sum(end <= f < stop for f in frames) >= spec['minimum_return_annotations']:
                targets.append(dict(gt=identity, start=start, end=end, stop=stop))
            # Next window (separate replay) starts after this return window plus re-enrollment.
            index = next((j for j, f in enumerate(frames) if f >= stop), len(frames)) + enroll - 1
    return targets


def provenance(config, tracking):
    cache = yaml.safe_load((ROOT / config['cache'] / 'source.yaml').read_text())
    return dict(cache=cache, mcbyte=tracking['mcbyte'], mcbyte_revision=tracking['mcbyte_revision'],
                arms=config['arms'], blackout=config['blackout'], format=1)


def _job(job):
    import cv2, torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    config, tracking, teacher = settings(job['config'])
    frames, records, truth_path = sequence_inputs(config, teacher, job['seq'])
    hidden = None
    if job['scenario'] == 'blackout':
        truth = ev.read_mots(truth_path, car_only=True)
        hidden = {f: rle for f in range(job['start'], job['end'])
                  for i, rle in truth.get(f, []) if i == job['gt']}
    rows, gallery_log, dropped = replay(tracking, config['arms'][job['arm']], frames, records,
                                        teacher['tracking']['min_mask_pixels'], hidden=hidden,
                                        stop=job.get('stop'), drop_spec=config['blackout'])
    out = Path(job['output'])
    write(rows, out)
    write(rows, out.with_suffix('.internal.txt'), internal=True)
    out.with_suffix('.gallery.json').write_text(json.dumps(dict(events=gallery_log, dropped=dropped)))
    return job


def jobs(config, tracking, teacher):
    root = ROOT / config['predictions']
    work, targets = [], {}
    for seq in teacher['data']['val_sequences']:
        frames, _, truth = sequence_inputs(config, teacher, seq)
        name = f'{seq:04d}'
        targets[name] = select_targets(truth, len(frames), config['blackout'])
        for arm in config['arms']:
            work.append(dict(scenario='natural', seq=seq, arm=arm, config=config['_path'],
                             output=str(root / 'natural' / arm / 'data' / f'{name}.txt')))
            for t in targets[name]:
                work.append(dict(scenario='blackout', seq=seq, arm=arm, config=config['_path'], **t,
                                 output=str(root / 'blackout' / arm / f'{name}_{t["gt"]}_{t["start"]}.txt')))
    return work, targets


def run_all(config, tracking, teacher):
    root = ROOT / config['predictions']
    root.mkdir(parents=True, exist_ok=True)
    marker = root / 'run.yaml'
    current = provenance(config, tracking)
    if marker.is_file() and yaml.safe_load(marker.read_text()) != current:
        raise ValueError(f'{root} was produced with other settings; move it or change `predictions`')
    marker.write_text(yaml.safe_dump(current))
    work, targets = jobs(config, tracking, teacher)
    (root / 'targets.yaml').write_text(yaml.safe_dump(targets))
    todo = [j for j in work if not Path(j['output']).with_suffix('.gallery.json').is_file()]
    print(f'{len(work)} replays ({len(work) - len(todo)} already complete); '
          f'{sum(len(v) for v in targets.values())} blackout targets', flush=True)
    with ProcessPoolExecutor(config['workers']) as pool:
        futures = [pool.submit(_job, j) for j in todo]
        for done, future in enumerate(as_completed(futures), 1):
            j = future.result()
            if done % 20 == 0 or done == len(futures):
                print(f'  {done}/{len(futures)} replays done (last: {j["scenario"]} {j["seq"]:04d} {j["arm"]})', flush=True)


def _rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(config, tracking, teacher):
    from utils.full_frame.mots_evaluation import evaluate as trackeval
    spec = config['evaluation']
    root = ROOT / config['predictions']
    output = ROOT / config['metrics']
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / teacher['data']['kitti_root']
    arms = list(config['arms'])
    targets = yaml.safe_load((root / 'targets.yaml').read_text())
    lengths = {f'{s:04d}': len(sequence_inputs(config, teacher, s)[0]) for s in teacher['data']['val_sequences']}

    # 1) Standard MOTS metrics on the natural videos.
    standard = trackeval(source, root / 'natural', arms, lengths, output / 'trackeval', print_results=False)
    standard = {row['model']: row for row in standard}

    # 2) Natural return events, reassociation claims, control check.
    natural_events, natural_claims, gallery_decisions, controlled = [], [], [], True
    for name in lengths:
        truth = ev.read_mots(source / 'instances_txt' / f'{name}.txt', car_only=True)
        internal = {}
        for arm in arms:
            path = root / 'natural' / arm / 'data' / f'{name}.txt'
            predicted = ev.read_mots(path)
            matches = ev.match(truth, predicted, spec['match_iou'])
            for e in ev.return_events(matches, truth, spec):
                natural_events.append(dict(arm=arm, seq=name, **e))
            for c in ev.reassociation_claims(matches, predicted, spec):
                natural_claims.append(dict(arm=arm, seq=name, **c))
            internal[arm] = path.with_suffix('.internal.txt').read_text()
            log = json.loads(path.with_suffix('.gallery.json').read_text())
            ids = _internal_ids(path) if log['events'] else {}
            for g in log['events']:
                gallery_decisions.append(dict(arm=arm, seq=name, **g, **_score_decision(g, ids, matches)))
        controlled &= len(set(internal.values())) == 1

    # 3) Controlled blackout outcomes (paired by target).
    blackout = []
    for name, items in targets.items():
        truth = ev.read_mots(source / 'instances_txt' / f'{name}.txt', car_only=True)
        for t in items:
            clipped = {f: v for f, v in truth.items() if f < t['stop']}
            for arm in arms:
                path = root / 'blackout' / arm / f'{name}_{t["gt"]}_{t["start"]}.txt'
                predicted = ev.read_mots(path)
                matches = ev.match(clipped, predicted, spec['match_iou'])
                found = ev.return_events(matches, clipped, spec, only={t['gt']: (t['start'], t['end'])})
                enrolled = any(t['gt'] in matches.get(f, {}) for f in range(t['start']))
                row = dict(arm=arm, seq=name, gt=t['gt'], start=t['start'], end=t['end'], stop=t['stop'])
                if found:
                    e = found[0]
                    row.update(outcome=e['outcome'], expected=e['expected'], got=e['got'],
                               last_frame=e['last_frame'], return_frame=e['return_frame'], gap=e['gap'])
                else:
                    row.update(outcome='unenrolled' if not enrolled else 'not_reacquired',
                               expected=None, got=None, last_frame=None, return_frame=None, gap=None)
                # Identity theft: the target's prior ID later claimed by another GT car.
                stolen = False
                if row['expected'] is not None:
                    stolen = any(pred == row['expected'] and gt != t['gt']
                                 for f in range(t['start'], t['stop']) for gt, pred in matches.get(f, {}).items())
                row['prior_id_stolen'] = stolen
                blackout.append(row)

    summary = _summarize(arms, standard, natural_events, natural_claims, blackout, gallery_decisions, controlled)
    (output / 'summary.yaml').write_text(yaml.safe_dump(summary, sort_keys=False))
    for rows, file in [(natural_events, 'natural_returns.csv'), (natural_claims, 'natural_claims.csv'),
                       (blackout, 'blackout.csv'), (gallery_decisions, 'gallery_decisions.csv')]:
        if rows:
            _rows(output / file, rows)
    _markdown(summary, output / 'summary.md')
    print((output / 'summary.md').read_text())
    return summary


def _majority(matches, pred, frames):
    votes = {}
    for f in frames:
        for gt, p in matches.get(f, {}).items():
            if p == pred:
                votes[gt] = votes.get(gt, 0) + 1
    return max(votes, key=votes.get) if votes else None


def _internal_ids(path):
    """{(frame, export_id): internal_track_id}; both files are written row-aligned."""
    out = {}
    with open(path) as exported, open(path.with_suffix('.internal.txt')) as internal:
        for a, b in zip(exported, internal):
            fa, ea = a.split()[:2]
            out[(int(fa), int(ea))] = int(b.split()[1])
    return out


def _score_decision(decision, internal, matches):
    """Was a gallery reconnection correct? GT majority of the stored identity's last
    tracklet versus GT majority of the new tracklet that received its ID."""
    export, new_track = decision['export_id'], decision['track_id']
    new_frames = sorted(f for (f, e), i in internal.items() if i == new_track)
    born = new_frames[0] if new_frames else decision['frame'] - 1
    old_frames = sorted(f for (f, e), i in internal.items() if e == export and i != new_track and f < born)
    tail = old_frames[-1:]
    for f in reversed(old_frames[:-1]):
        if tail[-1] - f > 1:
            break
        tail.append(f)
    old, new = _majority(matches, export, tail), _majority(matches, export, new_frames[:30])
    status = 'unscored' if old is None or new is None else ('correct' if old == new else 'incorrect')
    return dict(old_gt=old, new_gt=new, status=status, born=born,
                gap=(born - max(tail) - 1) if tail else None)


def _summarize(arms, standard, returns, claims, blackout, decisions, controlled):
    out = dict(controlled_internal_tracks_identical=bool(controlled), arms={})
    for arm in arms:
        r = [e for e in returns if e['arm'] == arm]
        c = [x for x in claims if x['arm'] == arm]
        b = [x for x in blackout if x['arm'] == arm]
        d = [x for x in decisions if x['arm'] == arm]
        scored_b = [x for x in b if x['outcome'] in ('correct', 'new_id', 'wrong_id')]
        out['arms'][arm] = dict(
            trackeval={k: float(v) if isinstance(v, float) else v for k, v in standard[arm].items() if k != 'model'},
            natural_returns=dict(all=ev.summarize_returns(r), long=ev.summarize_returns([e for e in r if e['long']]),
                                 short=ev.summarize_returns([e for e in r if not e['long']])),
            natural_reassociation=dict(all=ev.summarize_claims(c), long=ev.summarize_claims([x for x in c if x['long']]),
                                       short=ev.summarize_claims([x for x in c if not x['long']])),
            blackout=dict(targets=len(b), **ev.summarize_returns([dict(outcome=x['outcome']) for x in scored_b]),
                          unenrolled=sum(x['outcome'] == 'unenrolled' for x in b),
                          not_reacquired=sum(x['outcome'] == 'not_reacquired' for x in b),
                          prior_id_stolen=sum(x['prior_id_stolen'] for x in b)),
            gallery_reconnections=dict(total=len(d), **{k: sum(x['status'] == k for x in d) for k in ('correct', 'incorrect', 'unscored')}))
    if len(arms) >= 2 and blackout:
        base = arms[0]
        paired = {}
        for x in blackout:
            paired.setdefault((x['seq'], x['gt'], x['start']), {})[x['arm']] = x['outcome'] == 'correct'
        out['blackout_paired'] = {}
        for g in arms[1:]:
            only_g = sum(v[g] and not v[base] for v in paired.values())
            only_a = sum(v[base] and not v[g] for v in paired.values())
            out['blackout_paired'][g] = dict(baseline=base, pairs=len(paired), recovered_only_with=only_g,
                                             recovered_only_without=only_a, mcnemar_p=ev.mcnemar_exact(only_a, only_g))
    return out


def _fmt(value, pct=True):
    if value is None or value != value:
        return 'n/a'
    return f'{100 * value:.1f}%' if pct else f'{value:.2f}'


def _markdown(s, path):
    arms = list(s['arms'])
    lines = ['# Lost-object gallery ablation: results', '',
             f'Controlled check (internal tracks identical in both arms): **{s["controlled_internal_tracks_identical"]}**', '',
             '## Standard MOTS metrics (KITTI MOTS val, car)', '',
             '| Arm | HOTA | AssA | IDF1 | IDSW | sMOTSA |', '|---|---|---|---|---|---|']
    for arm in arms:
        t = s['arms'][arm]['trackeval']
        lines.append(f'| {arm} | {t["HOTA"]:.2f} | {t["AssA"]:.2f} | {t["IDF1"]:.2f} | {int(t["IDSW"])} | {t["sMOTSA"]:.2f} |')
    lines += ['', '## Natural returns: correct ID recovery rate', '',
              '| Arm | Stratum | Events | Correct | New ID | Wrong ID | Recovery rate [95% CI] |', '|---|---|---|---|---|---|---|']
    for arm in arms:
        for stratum in ('all', 'short', 'long'):
            r = s['arms'][arm]['natural_returns'][stratum]
            lines.append(f'| {arm} | {stratum} | {r["events"]} | {r["correct"]} | {r["new_id"]} | {r["wrong_id"]} | '
                         f'{_fmt(r["recovery_rate"])} [{_fmt(r["recovery_ci_low"])}, {_fmt(r["recovery_ci_high"])}] |')
    lines += ['', '## Natural reassociation claims: incorrect reassociation rate', '',
              '| Arm | Stratum | Claims | Correct | Incorrect | Unscored | Incorrect rate [95% CI] |', '|---|---|---|---|---|---|---|']
    for arm in arms:
        for stratum in ('all', 'short', 'long'):
            c = s['arms'][arm]['natural_reassociation'][stratum]
            lines.append(f'| {arm} | {stratum} | {c["claims"]} | {c["correct"]} | {c["incorrect"]} | {c["unscored"]} | '
                         f'{_fmt(c["incorrect_rate"])} [{_fmt(c["incorrect_ci_low"])}, {_fmt(c["incorrect_ci_high"])}] |')
    lines += ['', '## Controlled blackout (25 frames, beyond the 15-frame local buffer)', '',
              '| Arm | Targets | Scored | Correct | New ID | Wrong ID | Recovery rate [95% CI] | Unenrolled | Not reacquired | Prior ID stolen |',
              '|---|---|---|---|---|---|---|---|---|---|']
    for arm in arms:
        b = s['arms'][arm]['blackout']
        lines.append(f'| {arm} | {b["targets"]} | {b["events"]} | {b["correct"]} | {b["new_id"]} | {b["wrong_id"]} | '
                     f'{_fmt(b["recovery_rate"])} [{_fmt(b["recovery_ci_low"])}, {_fmt(b["recovery_ci_high"])}] | '
                     f'{b["unenrolled"]} | {b["not_reacquired"]} | {b["prior_id_stolen"]} |')
    for arm, p in s.get('blackout_paired', {}).items():
        lines += ['', f'Paired vs {p["baseline"]}: {arm} recovered {p["recovered_only_with"]} targets that {p["baseline"]} missed, '
                      f'and missed {p["recovered_only_without"]} that {p["baseline"]} recovered ({p["pairs"]} targets); exact McNemar p = {p["mcnemar_p"]:.3g}.']
    lines += ['', '## Gallery reconnection decisions (natural videos)', '', '| Arm | Total | Correct | Incorrect | Unscored |', '|---|---|---|---|---|']
    for arm in arms:
        g = s['arms'][arm]['gallery_reconnections']
        lines.append(f'| {arm} | {g["total"]} | {g["correct"]} | {g["incorrect"]} | {g["unscored"]} |')
    path.write_text('\n'.join(lines) + '\n')


def main(args=None):
    parser = argparse.ArgumentParser(prog='benchmark.py gallery', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', nargs='?', default='all', choices=['all', 'run', 'evaluate', 'cases'])
    parser.add_argument('--config', default=str(CONFIG), help='experiment YAML (default: configs/gallery_ablation.yaml)')
    parsed = parser.parse_args(args)
    stage = parsed.stage
    config, tracking, teacher = settings(parsed.config)
    config['_path'] = str(Path(parsed.config).resolve())
    if stage in ('all', 'run'):
        run_all(config, tracking, teacher)
    if stage in ('all', 'evaluate'):
        evaluate(config, tracking, teacher)
    if stage in ('all', 'cases') and config.get('cases'):
        from .cases import render
        render(config, teacher)
