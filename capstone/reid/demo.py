"""Show the pipeline on a video: masks + identities, with the lost-object gallery off and on side by side.

    python demo.py                                  # the bundled sample clip, samples/kitti_0011.mp4
    python demo.py --kitti 0016                     # KITTI MOTS val sequence from the local cache (no GPU needed)
    python demo.py --kitti 0002 --frames 300
    python demo.py --video drive.mp4                # any video: runs the network first
    python demo.py --video drive.mp4 --model pretrained   # untrained placeholder network, no training needed
    python demo.py --video drive.mp4 --mode gallery # single annotated video, gallery on

Both panels replay the identical masks and embeddings through the same McByte++ tracker; the only
difference is the gallery. Yellow outlines and labels mark tracks that took back an earlier ID.

--model auto (default) uses the fine-tuned Co-DINO model when checkpoints/teacher/co_dino_joint.best.pt and
../.teacher-env exist, and otherwise the placeholder: COCO-pretrained torchvision Mask R-CNN with untrained
mask-pooled features as embeddings (downloads itself, runs on CUDA or CPU). Train the real model with
`python train.py teacher`.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / 'samples/kitti_0011.mp4'


def kitti_inputs(sequence, start, count):
    from utils.experiments.gallery_ablation.command import sequence_inputs, settings
    config, _, teacher = settings()
    frames, records, _ = sequence_inputs(config, teacher, int(sequence))
    end = len(frames) if not count else min(len(frames), start + count)
    return frames[start:end], records[start:end], 10.0


def finetuned_available():
    import yaml
    env = Path(yaml.safe_load((ROOT / 'configs/teacher.yaml').read_text())['environment']).expanduser()
    env = env if env.is_absolute() else ROOT / env
    return (ROOT / 'checkpoints/teacher/co_dino_joint.best.pt').is_file() and (env / 'bin/python').is_file()


def video_inputs(video, out, count, start_seconds, model):
    import yaml
    if model == 'finetuned':
        from utils.teacher.launcher import launch
        launch('demo-extract', Path(video).resolve(), out, count or 0, start_seconds)
    else:
        from utils.demo.extract import extract
        extract(Path(video).resolve(), out, max_frames=count or 0, start_seconds=start_seconds, model='pretrained')
    frames = sorted((out / 'frames').glob('*.png'))
    frames = frames[:count] if count else frames
    records = [out / 'cache' / f'{p.stem}.pt' for p in frames]
    return frames, records, yaml.safe_load((out / 'info.yaml').read_text())['fps']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--kitti', default=None, help='KITTI MOTS validation sequence from data/, e.g. 0016')
    source.add_argument('--video', type=Path, help='any video file (default samples/kitti_0011.mp4)')
    parser.add_argument('--model', choices=('auto', 'finetuned', 'pretrained'), default='auto',
                        help='network for --video: fine-tuned Co-DINO, or the untrained placeholder (default auto)')
    parser.add_argument('--mode', choices=('side-by-side', 'gallery', 'no-gallery'), default='side-by-side')
    parser.add_argument('--threshold', type=float, help='gallery cosine threshold τ (default 0.70; 0.90 for the placeholder)')
    parser.add_argument('--frames', type=int, default=0, help='maximum frames to render (0 = all)')
    parser.add_argument('--start', type=float, default=0, help='start frame (KITTI) or second (video)')
    parser.add_argument('--out', type=Path, help='output MP4 (default data/demo/<name>_<mode>.mp4)')
    args = parser.parse_args(argv)

    sys.path.insert(0, str(ROOT))
    from utils.demo.render import render, replay_arms
    model = 'finetuned'
    if not args.kitti and not args.video:
        args.video = SAMPLE
    if args.video:
        model = args.model if args.model != 'auto' else 'finetuned' if finetuned_available() else 'pretrained'
        if model == 'pretrained':
            print('Using the placeholder network (COCO Mask R-CNN, untrained embeddings). '
                  'For the fine-tuned model run `python train.py teacher-setup` and `python train.py teacher`.', flush=True)
        name = args.video.stem + ('_placeholder' if model == 'pretrained' else '')
        frames, records, fps = video_inputs(args.video, ROOT / 'data/demo' / name, args.frames, args.start, model)
    else:
        name = f'kitti_{int(args.kitti):04d}'
        frames, records, fps = kitti_inputs(args.kitti, int(args.start), args.frames)
    import torch
    torch.set_num_threads(1)  # tracking works on many small mask tensors; extra CPU threads only contend
    if args.threshold is None:
        args.threshold = 0.90 if model == 'pretrained' else 0.70
    off = ('Gallery OFF', {'reid_reconnect_enabled': False})
    on = (f'Gallery ON (tau = {args.threshold:.2f})', {'reid_reconnect_enabled': True, 'reid_sim_thresh': args.threshold})
    arms = dict([off, on] if args.mode == 'side-by-side' else [on] if args.mode == 'gallery' else [off])
    print(f'Tracking {len(frames)} frames with McByte++ ({", ".join(arms)}); '
          f'about 30 seconds per panel', flush=True)
    results = replay_arms(frames, records, arms)
    out = args.out or ROOT / 'data/demo' / f'{name}_{args.mode}.mp4'
    footer = ('PLACEHOLDER network (COCO Mask R-CNN, untrained embeddings), not the fine-tuned model. '
              'Yellow = ID restored by the gallery.' if model == 'pretrained' else
              'Same masks + ReID embeddings in both panels; only the gallery differs. Yellow = ID restored by the gallery.'
              if len(arms) > 1 else 'Co-DINO + RefineMask masks, 256-D ReID embeddings, McByte++. Yellow = ID restored by the gallery.')
    counts = render(frames, results, out, fps=fps, footer=footer)
    for title, count in counts.items():
        print(f'{title}: {count} unique IDs, {len(results[title][1])} gallery reconnections')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
