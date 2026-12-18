"""Stand-in network for the demo when the fine-tuned weights are absent: no training, main environment.

torchvision's COCO-pretrained Mask R-CNN (ResNet-50 FPN v2, downloaded on first use) supplies car boxes
and masks. Its 256-channel FPN features, pooled inside each predicted mask, stand in for the learned 256-D
ReID embedding. These features were never trained to tell cars apart, so the gallery's decisions are much
less reliable than with the fine-tuned Co-DINO model; the demo labels this mode as a placeholder.
"""

import time
import torch
import torch.nn.functional as F
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

from utils.tracking.common import encode

COCO_CAR = 3
MIN_SCORE = 0.5  # the cache's 0.1 is tuned to the fine-tuned model; COCO Mask R-CNN needs a stricter cut
NAME = 'torchvision maskrcnn_resnet50_fpn_v2 COCO_V1 (placeholder, not fine-tuned)'


def load():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1).eval().to(device)
    return model, {'model': NAME, 'device': device}


@torch.inference_mode()
def predict(model, image, min_score):
    """Run on one RGB uint8 HxWx3 array; return a record in the tracking-cache format."""
    device = next(model.parameters()).device
    tensor = torch.from_numpy(image).permute(2, 0, 1).float().div(255).to(device)
    start = time.perf_counter()
    images, _ = model.transform([tensor])
    features = model.backbone(images.tensors)
    proposals, _ = model.rpn(images, features)
    detection = model.roi_heads(features, proposals, images.image_sizes)[0][0]
    keep = (detection['labels'] == COCO_CAR) & (detection['scores'] >= min_score)
    detection = {key: value[keep] for key, value in detection.items()}
    if len(detection['boxes']):
        pooled = model.roi_heads.mask_roi_pool(features, [detection['boxes']], images.image_sizes)
        weight = F.interpolate(detection['masks'], size=pooled.shape[-2:], mode='bilinear', align_corners=False)
        embedding = (pooled * weight).sum((2, 3)) / weight.sum((2, 3)).clamp_min(1e-6)
        embedding = embedding - embedding.mean(1, keepdim=True)  # ReLU features: centre before cosine
        detection['embeddings'] = F.normalize(embedding, dim=1)
    else:
        detection['embeddings'] = torch.zeros((0, 256), device=device)
    output = model.transform.postprocess([detection], images.image_sizes, [tuple(tensor.shape[-2:])])[0]
    output['masks'] = output['masks'] > 0.5
    output['embeddings'] = detection['embeddings']
    if device.type == 'cuda':
        torch.cuda.synchronize()
    record = encode(output, (time.perf_counter() - start) * 1000)
    record['size'] = list(tensor.shape[-2:])
    return record
