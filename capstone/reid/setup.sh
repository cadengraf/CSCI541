#!/usr/bin/env bash
# One-time setup for the demo. Run from this folder:  bash setup.sh        (add --full for training too)
#   1. main Python environment in ../.venv with the pinned requirements
#   2. pinned McByte++ tracker source (utils/vendor/) and its packages
#   3. COCO-pretrained Mask R-CNN weights, used as the placeholder network when the fine-tuned
#      checkpoint (checkpoints/teacher/co_dino_joint.best.pt) is absent
#   --full: also builds ../.teacher-env (Python 3.10 + mmdet/Co-DETR, needs conda) for training,
#           benchmarks and the fine-tuned model.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3.12}
command -v "$PY" >/dev/null 2>&1 || PY=python3
command -v git >/dev/null 2>&1 || { echo "Please install git first."; exit 1; }
command -v ffmpeg >/dev/null 2>&1 || echo "Note: without ffmpeg the demo writes MP4V video, which some players cannot open."

[ -x ../.venv/bin/python ] || "$PY" -m venv ../.venv
VENV=../.venv/bin/python
"$VENV" -m pip install --upgrade pip
"$VENV" -m pip install -r requirements.txt
"$VENV" benchmark.py trackers-setup
"$VENV" -c "from torchvision.models.detection import maskrcnn_resnet50_fpn_v2 as m, MaskRCNN_ResNet50_FPN_V2_Weights as W; m(weights=W.COCO_V1); print('Placeholder weights ready')"

if [ "${1:-}" = "--full" ]; then
    "$VENV" train.py teacher-setup
fi

echo
echo "Setup done. Next:"
echo "  source ../.venv/bin/activate"
echo "  python demo.py            # runs samples/kitti_0011.mp4 -> data/demo/kitti_0011_placeholder_side-by-side.mp4"
