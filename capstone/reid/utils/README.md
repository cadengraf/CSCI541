# Implementation map

The root scripts (`prepare.py`, `train.py`, `benchmark.py`) dispatch lazily through `cli/commands.py`.
Calling them with no command or `--help` starts no work.

| Folder | Responsibility |
|---|---|
| `experiments/gallery_ablation/` | **Final project.** Gallery on/off replay (`replay.py`), recovery and reassociation metrics with Wilson/McNemar statistics (`events.py`), target selection, parallel runs and evaluation (`command.py`), drift diagnostics, case rendering, figures, tests. |
| `demo/` | `demo.py`: network pass over any video (`extract.py`, teacher environment) and side-by-side gallery OFF/ON rendering (`render.py`). |
| `teacher/` | Co-DINO / RefineMask / 256-D ReID model: training, evaluation, isolated-environment launcher. |
| `tracking/` | Network-output cache, McByte++ adapter (`mcbyte.py`), tracker comparison and setup. |
| `full_frame/` | KITTI MOTS loading, simple local tracker, official TrackEval evaluation. |
| `data_sources/` | VRAI manifest preparation. |
| `experiments/detector_compare/` | Co-DINO versus RF-DETR Seg front-end comparison cited in the report. |
| `reid_teacher/`, `vehicle_reid/`, `benchmarking/`, `core/` | Frozen TransReID reference and shared helpers used by the detector comparison. |
| `cli/` | Command routing and project paths. |
| `vendor/` | Pinned upstream checkouts (McByte++, Co-DETR, TransReID, Cutie); not in Git. |
