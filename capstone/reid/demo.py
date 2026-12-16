"""Show the pipeline on a video: masks + identities, with the lost-object gallery off and on side by side.

    python demo.py                                  # KITTI MOTS val sequence 0016 from the cache (no GPU needed)
    python demo.py --kitti 0002 --frames 300
    python demo.py --video drive.mp4                # any video: runs the network first (CUDA, ../.teacher-env)
    python demo.py --video drive.mp4 --mode gallery # single annotated video, gallery on

Both panels replay the identical masks and embeddings through the same McByte++ tracker; the only
difference is the gallery. Yellow outlines and labels mark tracks that took back an earlier ID.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def kitti_inputs(sequence, start, count):
    from utils.experiments.gallery_ablation.command import sequence_inputs, settings
    config, _, teacher = settings()
    frames, records, _ = sequence_inputs(config, teacher, int(sequence))
    end = len(frames) if not count else min(len(frames), start + count)
    return frames[start:end], records[start:end], 10.0


def video_inputs(video, out, count, start_seconds):
    import yaml
    from utils.teacher.launcher import launch
    launch('demo-extract', Path(video).resolve(), out, count or 0, start_seconds)
    frames = sorted((out / 'frames').glob('*.png'))
    records = [out / 'cache' / f'{p.stem}.pt' for p in frames]
    return frames, records, yaml.safe_load((out / 'info.yaml').read_text())['fps']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--kitti', default=None, help='KITTI MOTS validation sequence, e.g. 0016 (default)')
    source.add_argument('--video', type=Path, help='any video file (needs CUDA and ../.teacher-env)')
    parser.add_argument('--mode', choices=('side-by-side', 'gallery', 'no-gallery'), default='side-by-side')
    parser.add_argument('--threshold', type=float, default=0.70, help='gallery cosine threshold τ (default 0.70)')
    parser.add_argument('--frames', type=int, default=0, help='maximum frames to render (0 = all)')
    parser.add_argument('--start', type=float, default=0, help='start frame (KITTI) or second (video)')
    parser.add_argument('--out', type=Path, help='output MP4 (default data/demo/<name>_<mode>.mp4)')
    args = parser.parse_args(argv)

    sys.path.insert(0, str(ROOT))
    from utils.demo.render import render, replay_arms
    if args.video:
        name = args.video.stem
        frames, records, fps = video_inputs(args.video, ROOT / 'data/demo' / name, args.frames, args.start)
    else:
        name = f'kitti_{int(args.kitti or 16):04d}'
        frames, records, fps = kitti_inputs(args.kitti or 16, int(args.start), args.frames)
    off = ('Gallery OFF', {'reid_reconnect_enabled': False})
    on = (f'Gallery ON (tau = {args.threshold:.2f})', {'reid_reconnect_enabled': True, 'reid_sim_thresh': args.threshold})
    arms = dict([off, on] if args.mode == 'side-by-side' else [on] if args.mode == 'gallery' else [off])
    print(f'Replaying {len(frames)} frames through McByte++ ({", ".join(arms)})', flush=True)
    results = replay_arms(frames, records, arms)
    out = args.out or ROOT / 'data/demo' / f'{name}_{args.mode}.mp4'
    footer = ('Same masks + ReID embeddings in both panels; only the gallery differs. Yellow = ID restored by the gallery.'
              if len(arms) > 1 else 'Co-DINO + RefineMask masks, 256-D ReID embeddings, McByte++. Yellow = ID restored by the gallery.')
    counts = render(frames, results, out, fps=fps, footer=footer)
    for title, count in counts.items():
        print(f'{title}: {count} unique IDs, {len(results[title][1])} gallery reconnections')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
