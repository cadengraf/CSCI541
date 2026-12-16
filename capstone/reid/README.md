# Lost-object gallery ablation (CSCI 541 final project)

Does a lost-object gallery help an online tracker recover vehicle identities? This project builds a
tracking pipeline from a pretrained segmentation model with a learned appearance (ReID) branch, then runs a
controlled comparison with and without McByte++'s lost-object gallery on KITTI MOTS.

- **Report:** [docs/report/Graf_Brown_CSCI541_Final_Report.pdf](docs/report/Graf_Brown_CSCI541_Final_Report.pdf)
  (Overleaf source: [docs/report/overleaf.zip](docs/report/overleaf.zip))
- **Technical write-up:** [docs/gallery_ablation.md](docs/gallery_ablation.md)
- **Result tables and per-event CSVs:** [docs/gallery_ablation_results/](docs/gallery_ablation_results/)

## Pipeline

```text
frame → Co-DINO (ViT-L) + RefineMask → boxes, masks
                     └─ mask-pooled ROI features → 256-D ReID embedding
                                       ↓
      McByte++ tracker (Kalman, ByteTrack matching, camera-motion compensation)
                                       ↓
      lost-object gallery: deleted tracks' embeddings; new tracks may reclaim an old ID   ← switched on/off
```

## Demo

```bash
python demo.py                                   # KITTI MOTS val sequence 0016, gallery OFF | ON (cached, ~20 s, no GPU)
python demo.py --kitti 0002 --frames 300         # another validation sequence
python demo.py --video my_drive.mp4              # any video: runs the network first (CUDA + ../.teacher-env)
python demo.py --video my_drive.mp4 --mode gallery --threshold 0.9   # single annotated video
```

Output goes to `data/demo/<name>_<mode>.mp4` (H.264). Both panels replay the same masks and embeddings
through the same tracker; yellow outlines and banners mark IDs the gallery restored. Videos are sampled to
10 fps, the frame rate the tracker settings assume.

## Reproduce

From `capstone/reid`, with `../.venv` active. Each script prints its commands with `--help`.

```bash
python prepare.py kitti                 # unpack KITTI MOTS (archives named in config.yaml)
python prepare.py vrai                  # VRAI identity manifests for ReID training
python train.py teacher-setup           # isolated Python 3.10 env for Co-DINO (../.teacher-env)
python train.py teacher                 # fine-tune segmentation + ReID model (configs/teacher.yaml)
python benchmark.py teacher             # KITTI MOTS / VRAI evaluation of the trained model
python benchmark.py trackers-setup      # pinned McByte++ and tracker sources into utils/vendor/
python benchmark.py trackers            # cache masks + embeddings once, benchmark trackers

python benchmark.py gallery                                              # primary ablation (~2 min)
python benchmark.py gallery --config configs/gallery_sensitivity.yaml run
python benchmark.py gallery --config configs/gallery_sensitivity.yaml evaluate
python -m utils.experiments.gallery_ablation.diagnostics
python -m utils.experiments.gallery_ablation.paper_figures
python docs/report/build_report.py --template <IEEE Word template>      # Word + PDF report
python docs/report/export_latex.py                                       # Overleaf project
```

The ablation replays cached network outputs, so it needs only `data/tracking/teacher_cache/`, KITTI MOTS
and `utils/vendor/McBytePlusPlus`; training and caching need a CUDA GPU. `python benchmark.py detectors`
repeats the Co-DINO versus RF-DETR Seg front-end comparison cited in the report ([guide](docs/detector_compare.md)).

## Layout

- `prepare.py`, `train.py`, `benchmark.py`: entry points; routing in `utils/cli/commands.py`. `demo.py`: annotated video.
- `configs/`: experiment settings (`gallery_ablation.yaml`, `gallery_sensitivity.yaml`, `tracking.yaml`, `teacher.yaml`, ...).
- `utils/`: implementation ([map](utils/README.md)).
- `docs/`: report, write-up, results and figures ([index](docs/README.md)).
- `data/`, `checkpoints/`, `metrics/`, `utils/vendor/`: local datasets, weights, generated outputs and pinned
  third-party code; not in Git.

Tests: `python -m unittest utils.experiments.gallery_ablation.tests.test_events utils.cli.tests.test_commands`.
