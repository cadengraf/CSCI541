"""Run the segmentation + ReID network over a video.

model="finetuned" uses the trained Co-DINO checkpoint (teacher environment, CUDA); model="pretrained" uses
the untrained placeholder in utils/demo/placeholder.py (main environment, CUDA or CPU).

Frames are sampled to about `target_fps` (KITTI runs at 10 fps, which the tracker settings assume) and
written next to their cached predictions, in the same format as the KITTI tracking cache. Resumable.
"""

from pathlib import Path
import cv2
import torch
import yaml

from utils.tracking.common import read, save


def extract(video, out, target_fps=10.0, max_frames=0, start_seconds=0.0, model='finetuned'):
    video, out = Path(video), Path(out)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f'Cannot open video {video}')
    fps = capture.get(cv2.CAP_PROP_FPS) or target_fps
    every = max(1, round(fps / target_fps))
    first = int(round(start_seconds * fps))
    (out / 'frames').mkdir(parents=True, exist_ok=True)
    (out / 'cache').mkdir(parents=True, exist_ok=True)
    settings = read()
    if model == 'pretrained':
        from utils.demo.placeholder import MIN_SCORE, load, predict
        network, provenance = load()
        settings['cache_min_score'] = max(settings['cache_min_score'], MIN_SCORE)
    else:
        from utils.tracking.cache import load_teacher, predict
        network, _, provenance = load_teacher()
    info = dict(video=str(video.resolve()), source_fps=float(fps), every=every, fps=float(fps / every),
                start_frame=first, min_score=settings['cache_min_score'], **provenance)
    info_path = out / 'info.yaml'
    if info_path.is_file():
        previous = yaml.safe_load(info_path.read_text())
        if {k: previous.get(k) for k in info} != info:
            raise ValueError(f'{out} holds a different video or model; choose another --out folder')
    info_path.write_text(yaml.safe_dump(info))
    index, kept = 0, 0
    while True:
        ok, frame = capture.read()
        if not ok or (max_frames and kept >= max_frames):
            break
        if index >= first and (index - first) % every == 0:
            image_path, record_path = out / 'frames' / f'{kept:06d}.png', out / 'cache' / f'{kept:06d}.pt'
            if not record_path.is_file():
                cv2.imwrite(str(image_path), frame)
                save(predict(network, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), settings['cache_min_score']), record_path)
            kept += 1
            if kept % 50 == 0:
                print(f'Network pass: {kept} frames', flush=True)
        index += 1
    capture.release()
    if not kept:
        raise ValueError('No frames were read from the video')
    print(f'Network pass done: {kept} frames at {info["fps"]:.1f} fps -> {out}', flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
