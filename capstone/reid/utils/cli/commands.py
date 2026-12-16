"""Command routing for prepare.py, train.py and benchmark.py (CSCI 541 final project)."""
import argparse
from importlib import import_module
import sys


COMMANDS = {
    'prepare': {
        'kitti': 'Unpack the KITTI MOTS archives named in config.yaml',
        'vrai': 'Build the VRAI identity manifests used to train the ReID branch',
    },
    'train': {
        'teacher-setup': 'Create the isolated Python 3.10 environment for Co-DINO / RefineMask',
        'teacher-check': 'One-batch smoke test of the segmentation + ReID model (no checkpoint written)',
        'teacher': 'Fine-tune the shared Co-DINO / RefineMask / ReID model (configs/teacher.yaml)',
        'reid-teacher': 'Train the TransReID reference used in the detector comparison',
    },
    'benchmark': {
        'gallery': 'FINAL PROJECT: lost-object gallery on/off ablation on KITTI MOTS val',
        'teacher': 'Evaluate the trained teacher (KITTI MOTS HOTA, VRAI retrieval)',
        'trackers-setup': 'Install the pinned tracker repositories into utils/vendor',
        'trackers': 'Cache teacher masks/embeddings and benchmark the trackers on KITTI MOTS val',
        'trackers-check': 'Short smoke test of the tracker cache and comparison',
        'detectors': 'Co-DINO versus RF-DETR Seg front-end comparison (frozen TransReID + local tracker)',
    },
}


def _prepare_kitti(args):
    if args:
        raise SystemExit('prepare.py kitti uses config.yaml and accepts no extra arguments')
    from pathlib import Path
    import yaml
    from utils.cli.config import CONFIG
    from utils.full_frame.kitti import unpack_kitti
    settings = yaml.safe_load(CONFIG.read_text())['full_frame']
    resolve = lambda value: Path(value).expanduser() if Path(value).expanduser().is_absolute() else CONFIG.parent / value
    return unpack_kitti(resolve(settings['data_root']), resolve(settings['images_archive']),
                        resolve(settings['labels_archive']))


def _launch(mode):
    return lambda args: import_module('utils.teacher.launcher').launch(mode)


def _trackers(check):
    def run(args):
        import_module('utils.teacher.launcher').launch('tracking-cache-check' if check else 'tracking-cache')
        return import_module('utils.tracking.comparison').run(check=check)
    return run


ROUTES = {
    ('prepare', 'kitti'): _prepare_kitti,
    ('prepare', 'vrai'): lambda args: import_module('utils.data_sources.vrai').main(),
    ('train', 'teacher-setup'): lambda args: import_module('utils.teacher.launcher').setup(),
    ('train', 'teacher-check'): _launch('check'),
    ('train', 'teacher'): _launch('train'),
    ('train', 'reid-teacher'): lambda args: import_module('utils.reid_teacher.training').train(check='--check' in args),
    ('benchmark', 'gallery'): lambda args: import_module('utils.experiments.gallery_ablation.command').main(args),
    ('benchmark', 'teacher'): _launch('eval'),
    ('benchmark', 'trackers-setup'): lambda args: import_module('utils.tracking.setup').run(),
    ('benchmark', 'trackers'): _trackers(check=False),
    ('benchmark', 'trackers-check'): _trackers(check=True),
    ('benchmark', 'detectors'): lambda args: import_module('utils.experiments.detector_compare.command').main(args),
}


def help_parser(kind):
    examples = '\n'.join(f'  {name:<16} {description}' for name, description in COMMANDS[kind].items())
    return argparse.ArgumentParser(prog=f'{kind}.py', description=f'{kind} commands. Without a command, only help is printed.',
                                   formatter_class=argparse.RawDescriptionHelpFormatter,
                                   epilog='Commands:\n' + examples + '\n\nAll long runs are user-launched.')


def dispatch(kind, args=None):
    args = list(sys.argv[1:] if args is None else args)
    if not args or args[0] in ('-h', '--help'):
        help_parser(kind).print_help()
        return
    route = ROUTES.get((kind, args[0]))
    if route is None:
        help_parser(kind).error(f'unknown command {args[0]!r}')
    return route(args[1:])
