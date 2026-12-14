# Where each addition goes in the report builder

The edited report is `~/Downloads/kirkochains_PJ2_report_v2.html`. If you rebuild the report in the web builder instead, paste the blocks below into the named answer boxes. `[FILL: ...]` means only you can supply that value.

---

## 1. Part 1 → "One thing I checked or corrected in the generated code (1.1)"

> I verified the generated model against the specification at three concrete points rather than just comparing names: (1) the first convolution is 5x5 with padding 2 and the other three are 3x3 with stride 1 and padding 1, each followed by MaxPool2d(2), so the spatial size goes 64 -> 32 -> 16 -> 8; (2) the final feature map is 128 x 8 x 8 = 8,192 values, exactly the input dimension of the first nn.Linear(8192, 256); (3) sum(p.numel() for p in model.parameters()) printed 2,341,061, which matches the hand calculation below. check_onnx(..., part="part1") accepted the exported graph, and ONNXRuntime scored 0.880 (88.0%) on the 500 held-out validation images.

## 2. Part 1 → new subsection after 1.1: "Layer table and parameter calculation (1.2)"

| Layer | Output shape | Parameters |
|---|---|---|
| Input, `(x-0.5)/0.25` inside `forward()` | 3x64x64 | 0 |
| Conv1 3->32, 5x5, pad 2 + ReLU; MaxPool 2x2 | 32x32x32 | (3·32·5·5)+32 = 2,432 |
| MaxPool1 | 32x32x32 | 0 |
| Conv2 32->64, 3x3, pad 1 + ReLU; MaxPool 2x2 | 64x16x16 | (32·64·9)+64 = 18,496 |
| MaxPool2 | 64x16x16 | 0 |
| Conv3 64->128, 3x3, pad 1 + ReLU; MaxPool 2x2 | 128x8x8 | (64·128·9)+128 = 73,856 |
| MaxPool3 | 128x8x8 | 0 |
| Conv4 128->128, 3x3, pad 1 + ReLU | 128x8x8 | (128·128·9)+128 = 147,584 |
| Flatten | 8,192 | 0 |
| Linear 8192->256 + ReLU + Dropout(0.5) | 256 | (8,192·256)+256 = 2,097,408 |
| Linear 256->5 (logits) | 5 | (256·5)+5 = 1,285 |
| **Total** | | **2,341,061** |

Backbone = 242,368; Flatten head = 2,098,693.

## 3. Part 1 → new subsection: "Training curve (1.2)"

The curve is already embedded in `kirkochains_PJ2_report_v2.html` (source file `/tmp/opencode/pj2_runs/training_curves.png`). Caption:

> Figure 1. Training loss (left) and validation accuracy (right) over 50 epochs on the same 4,500-image training split with the seed-0 500-image validation split. Best-validation-accuracy weights retained. Best validation accuracy: Part 1 88.0%, Part 2 86.0%, Part 3 87.8%. The ablation (below) reached 89.2%.

## 4. Part 1 → "Part 1 submission ID; public and hidden accuracy; hidden accuracy per slice (1.3)"

> Figure 2 shows submission #22 (baseline-cnn): public 86.4%, hidden 51.7%, pass, per-slice C 84%, L 64%, R 66%, U 50%, D 42%, same prediction 18%. The site also confirmed the Flatten architecture, 2,341,061 parameters, and successful ONNX validation.

## 5. Hints → "Why does the baseline fail? Which layer causes it?"

> The main source of translation sensitivity is the Flatten layer followed by the fully connected classification layer. Flatten unrolls [128, 8, 8] into 8,192 positions with their coordinates baked in, and the Linear after it learns a fixed weight for each fixed position. The model therefore learns position-tuned features such as "airplane pixels live around this spot of the 8x8 grid." An 8 px shift moves the feature map, so each spatial slot receives a different neighborhood and the linear head sees a different pattern. That is why U/D are much worse than L/R: a vertical shift is not covered by the flip-only augmentation, while horizontal shifts are partly familiar.

Append to the GAP-prediction answer:

> Caveat: GAP is invariant to permutations of an already-computed feature map, but padding and pooling boundaries change the activations themselves, so the whole CNN is not perfectly translation-invariant and identical predictions are not guaranteed for every translated image.

## 6. Hints → "Which rows did you pick, and what does each one show? (2.1)"

| Row | What it shows |
|---|---|
| Airplane row 1 | Correct on center and right; wrong on left, up, and down. |
| Airplane row 2 | Correct on center, left, right, and down; wrong on up. |
| [FILL: class, e.g. ship / horse] | [FILL: which columns are correct/wrong and what that shows.] |

## 7. Part 2 → "Prompt and head-only check (2.2)" — add two subsections after it

Head calculation:

| Part 2 head layer | Parameters |
|---|---|
| AdaptiveAvgPool2d(1) + Flatten | 0 |
| Linear 128->256 + ReLU + Dropout(0.5) | 128·256 + 256 = 33,024 |
| Linear 256->5 | 256·5 + 5 = 1,285 |
| **New head total** | **34,309** |
| **Whole model** | **242,368 + 34,309 = 276,677** |

Then paste the diff from `diff -u train_baseline.py train_gap.py` (full text is in the v2 HTML under "Head-only diff (2.2)").

## 8. Part 2 → "Part 1 vs Part 2" — replace the plain-text block with this table

| Metric | Part 1 (#22) | Part 2 (#23) |
|---|---|---|
| Public accuracy | 86.4% | 82.8% |
| Hidden accuracy | 51.7% | 83.6% |
| Parameters | 2,341,061 | 276,677 |
| Best validation accuracy | 88.0% | 86.0% |
| Center / Left / Right | 84% / 64% / 66% | 72% / 72% / 70% |
| Up / Down | 50% / 42% | 72% / 76% |
| Same prediction | 18% | 92% |

## 9. Part 3 → "(3.1)" answer — replace entirely

> Part 3 keeps Part 2's translation-invariant GAP head and replaces the backbone with a 3x3 stem plus six residual stages, each with two 3x3 convolutions (13 3x3 convolutions in total) and three 1x1 projection convolutions where the channel count or stride changes. Every convolution is followed by BatchNorm and ReLU; Dropout(0.4) is used only in the head, and augmentation remains flip-only. This combines VGG-style repeated 3x3 convolutions, ResNet-style identity shortcuts, BatchNorm, NiN-style 1x1 projections, and GAP. The extra depth should improve accuracy because BatchNorm and the shortcuts make a deeper network trainable, while GAP preserves the translation robustness demonstrated in Part 2.
>
> Parameter-count note: PyTorch reports 2,759,205 trainable parameters, including 4,544 BatchNorm gamma/beta values across 16 BatchNorm layers. The server reports 2,756,935. Inspecting part3_cnn.onnx shows 2,756,933 float initializer elements plus two scalar constants (0.5 and 0.25) used by the (x-0.5)/0.25 normalisation inside forward(), giving 2,756,935. The TorchScript exporter folds each BatchNorm into its preceding convolution (gamma into the Conv weights, beta into a Conv bias of 2,272 values), so gamma is not stored separately; subtracting 2,272 and adding the two constants explains the exact 2,270 difference. Both counts are below the 3,000,000 limit.

## 10. Part 3 → "Controlled evidence and ablation" — replace the plain-text block

| Model | Params | Best val acc | C | L | R | U | D | Same |
|---|---|---|---|---|---|---|---|---|
| Part 2 GAP CNN (#23) | 276,677 | 86.0% | 72 | 72 | 70 | 72 | 76 | 92 |
| Part 3 full residual CNN (#25) | 2,759,205 | 87.8% | 80 | 82 | 80 | 80 | 82 | 98 |
| Part 3 + extra augmentation (#24) | 2,759,205 | [FILL: % from extra-augmentation run] | 86 | 84 | 84 | 84 | 86 | 98 |
| Ablation: no residual shortcuts | 2,715,301 | 89.2% | [FILL: site] | [FILL: site] | [FILL: site] | [FILL: site] | [FILL: site] | [FILL: site] |

Add this local translation test (500 seed-0 validation images, 32x32 photo shifted 8 px on the grey 64x64 canvas, exported ONNX models run with onnxruntime):

| Model | C | L | R | U | D | Same prediction |
|---|---|---|---|---|---|---|
| Part 1 Flatten | 88.0% | 71.6% | 77.0% | 63.0% | 53.8% | 24.2% |
| Part 2 GAP | 86.0% | 86.0% | 85.2% | 86.2% | 85.4% | 96.4% |
| Part 3 full residual | 87.8% | 88.0% | 87.0% | 87.8% | 86.8% | 96.2% |
| Part 3 ablation, no residual | 89.2% | 87.0% | 88.0% | 87.6% | 86.6% | 87.0% |

Ablation interpretation: "Removing the shortcuts changed best validation accuracy from 87.8% to 89.2% and changed translated-column accuracies only slightly (left 88.0% -> 87.0%, up 87.8% -> 87.6%), but reduced the same-prediction rate from 96.2% to 87.0%. The shortcuts did not improve top-line accuracy on 4,500 images — BatchNorm alone trains this depth well — but they do appear to make predictions more consistent across translated views. [FILL: site Hints columns for the ablation if submitted.]"

## 11. Part 3 → "Best Part 3 submission ... rank (3.3, 3.4)" and "Every Part 3 submission"

- Best passing submission: #24 (public 86.3%, hidden 85.4%, pass); best flip-only: #25.
- Submission table: #24 = extra augmentation, #25 = flip-only, plus the ablation submission — fill public/hidden/status for #25 and the ablation.
- State explicitly which submission is final and why.
- Add: "My Part 3 leaderboard rank at submission time was [FILL: rank]."

## 12. Format

Main body = Part 1, Hints, Part 2, Part 3 (design → controlled evidence → results/leaderboard). Appendices = all prompts and the full training scripts. Export to `~/Downloads/kirkochains_PJ2_Report.pdf` with:

```bash
google-chrome --headless --disable-gpu --no-sandbox \
  --print-to-pdf=/home/megrad/Downloads/kirkochains_PJ2_Report.pdf \
  --no-pdf-header-footer \
  file:///home/megrad/Downloads/kirkochains_PJ2_report_v2.html
```
