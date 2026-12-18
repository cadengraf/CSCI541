"""Replay cached network outputs through McByte++ and render an annotated (side-by-side) video."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import cv2
import numpy as np
from pycocotools import mask as mask_utils

from utils.experiments.gallery_ablation.command import settings
from utils.experiments.gallery_ablation.replay import run

FONT = cv2.FONT_HERSHEY_SIMPLEX
RECOVERED = (0, 230, 255)  # BGR yellow outline for IDs the gallery restored
BANNER_FRAMES = 25          # how long a gallery event stays on screen


def replay_arms(frames, records, arms):
    """arms: {title: tracker overrides}. Returns {title: (rows, gallery events)} from identical inputs."""
    _, tracking, teacher = settings()
    results = {}
    for number, (title, overrides) in enumerate(arms.items(), 1):
        label = f'Tracking {number}/{len(arms)} ({title})'
        report = lambda done, total: print(f'  {label}: frame {done}/{total}', flush=True)
        rows, events, _ = run(tracking, overrides, frames, records, teacher['tracking']['min_mask_pixels'],
                              progress=report)
        results[title] = (rows, events)
    return results


def _color(identity):
    rng = np.random.default_rng(int(identity) * 7919 + 13)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def _text(canvas, text, origin, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(canvas, text, origin, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(canvas, text, origin, FONT, scale, color, thick, cv2.LINE_AA)


def _panel(image, rows, title, subtitle, banners, seen):
    canvas = image.copy()
    labels = []
    for internal, export, rle in rows:
        mask = mask_utils.decode(rle).astype(bool)
        if not mask.any():
            continue
        seen.add(export)
        color = np.array(_color(export), dtype=np.uint8)
        canvas[mask] = (0.5 * canvas[mask] + 0.5 * color).astype(np.uint8)
        recovered = export != internal  # the gallery relabelled this track with an earlier ID
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, RECOVERED if recovered else tuple(int(c) for c in color), 3 if recovered else 1)
        ys, xs = np.nonzero(mask)
        if len(xs) < 500 and not recovered:  # keep distant cars unlabelled to avoid clutter
            continue
        labels.append((int(xs.min()), max(40, int(ys.min()) - 5), f'ID {export}', recovered))
    for x, y, label, recovered in labels:
        _text(canvas, label, (x, y), 0.55, RECOVERED if recovered else (255, 255, 255), 2 if recovered else 1)
    height, width = canvas.shape[:2]
    cv2.rectangle(canvas, (0, 0), (width, 30), (20, 20, 20), -1)
    _text(canvas, title, (8, 21), 0.65, (255, 255, 255), 2)
    _text(canvas, f'{subtitle}   unique IDs so far: {len(seen)}', (min(width - 330, 8 + 13 * len(title)), 21), 0.5)
    for i, banner in enumerate(banners[-2:]):
        y = height - 12 - 26 * i
        cv2.rectangle(canvas, (0, y - 19), (width, y + 7), (0, 0, 0), -1)
        _text(canvas, banner, (8, y), 0.55, RECOVERED, 1)
    return canvas


def render(frames, results, out, fps=10.0, footer=None, max_width=1920):
    """results: ordered {title: (rows, events)}; one panel per arm, stacked to fit max_width."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    first = cv2.imread(str(frames[0]))
    height, width = first.shape[:2]
    titles = list(results)
    vertical = len(titles) > 1 and width / height > 2.0  # wide KITTI frames stack top/bottom
    columns = 1 if vertical else len(titles)
    scale = min(1.0, max_width / (width * columns))
    seen = {title: set() for title in titles}
    events = {title: {e['frame'] - 1: e for e in results[title][1]} for title in titles}
    banners = {title: [] for title in titles}
    temporary = Path(tempfile.mkdtemp()) / 'video.mp4'
    writer = None
    for frame, path in enumerate(frames):
        image = cv2.imread(str(path))
        panels = []
        for title in titles:
            rows, _ = results[title]
            event = events[title].get(frame)
            if event:
                banners[title].append((frame, f'Gallery: track {event["track_id"]} took back ID {event["export_id"]} '
                                              f'(cosine {event["similarity"]:.2f}, bank of {event["bank_size"]})'))
            active = [text for start, text in banners[title] if frame - start < BANNER_FRAMES]
            subtitle = f'frame {frame}'
            panels.append(_panel(image, rows[frame], title, subtitle, active, seen[title]))
        canvas = np.vstack(panels) if vertical else np.hstack(panels)
        if footer:
            bar = np.full((34, canvas.shape[1], 3), 20, np.uint8)
            _text(bar, footer, (8, 23), 0.5)
            canvas = np.vstack([canvas, bar])
        if scale < 1.0:
            canvas = cv2.resize(canvas, (int(canvas.shape[1] * scale) // 2 * 2, int(canvas.shape[0] * scale) // 2 * 2),
                                interpolation=cv2.INTER_AREA)
        else:
            canvas = canvas[:canvas.shape[0] // 2 * 2, :canvas.shape[1] // 2 * 2]
        if writer is None:
            writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'), fps, (canvas.shape[1], canvas.shape[0]))
        writer.write(canvas)
        if (frame + 1) % 100 == 0 or frame + 1 == len(frames):
            print(f'  Drawing video: frame {frame + 1}/{len(frames)}', flush=True)
    writer.release()
    if shutil.which('ffmpeg'):  # re-encode to H.264 so the video plays in browsers and slide decks
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(temporary), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                        '-crf', '20', '-movflags', '+faststart', str(out)], check=True)
    else:
        shutil.move(str(temporary), out)
    shutil.rmtree(temporary.parent, ignore_errors=True)
    return {title: len(seen[title]) for title in titles}
