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

## 1. Setup

Needs Linux, Python 3.10+ (3.12 used), git and ffmpeg; an NVIDIA GPU is recommended (the demo also runs on
CPU, slowly). From this `reid/` folder:

```bash
bash setup.sh              # ../.venv, pinned McByte++ tracker, placeholder model weights (~10 min, several GB)
bash setup.sh --full       # also ../.teacher-env (Python 3.10 + Co-DETR, needs conda) for training/benchmarks
source ../.venv/bin/activate
```

## 2. Demo

```bash
python demo.py                                    # samples/kitti_0011.mp4, gallery OFF | ON side by side
python demo.py --video my_drive.mp4               # any video
python demo.py --video my_drive.mp4 --mode gallery   # one annotated video, gallery on
```

Output goes to `data/demo/<name>_<mode>.mp4`. Both panels replay the same masks and embeddings through the
same tracker; yellow outlines and banners mark IDs the gallery restored. Videos are sampled to 10 fps.

**Which network runs.** The fine-tuned model (`checkpoints/teacher/co_dino_joint.best.pt`, 1.5 GB) is too
large for the submission. Without it, the demo uses a **placeholder**: torchvision's COCO-pretrained Mask
R-CNN for masks, and its untrained mask-pooled features as embeddings. The pipeline runs end to end, but the
embeddings were never trained to tell cars apart, so gallery decisions are much less reliable, and the
video says "PLACEHOLDER" in its footer. To use the real model, place the checkpoint at that path (with
`bash setup.sh --full`) or train it (below); `demo.py` then picks it automatically (`--model` overrides).

## 3. Training and benchmarks (optional)

Needs `bash setup.sh --full`, a CUDA GPU (an RTX 4090 with 24 GB was used), and the datasets, which are not
included: KITTI MOTS (`data_tracking_image_2.zip` and `instances_txt.zip` in `data/kitti_mots/archives/`)
and VRAI (extracted to `data/aerial/vrai/`). Fine-tuning runs 12 epochs (about 48,600 steps), an estimated
8 to 12 hours on that GPU. Each script prints its commands with `--help`. Quick checks that train nothing:
`python train.py teacher-check` and `python benchmark.py trackers-check`.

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
