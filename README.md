# Medical Image Segmentation with SAM + LoRA

Fine-tuning Meta's Segment Anything Model (SAM) on the Kvasir-SEG polyp segmentation dataset using Low-Rank Adaptation (LoRA), to study how a natural-image foundation model transfers to the medical imaging domain — and whether parameter-efficient fine-tuning can close that gap.

## Project Overview

SAM was trained on ~1 billion masks from natural photographs. Medical images (endoscopy, in this case) look nothing like natural images — low contrast, ambiguous boundaries, no crisp "object" edges. This project measures that domain gap directly, then attempts to close it by freezing SAM's image encoder and training only small LoRA adapters in its attention layers, together with the lightweight mask decoder.

**Core question:** Can a foundation model be adapted to a new domain by training a small fraction of its parameters, and what does that adaptation actually change about its behavior?

## Tech Stack

- `transformers` — SAM model + processor
- `peft` — LoRA wrapping
- `kagglehub` — data loading
- `torch` (`autocast`, `GradScaler`) — mixed-precision training
- `opencv` — mask processing
- `Gradio` / `Hugging Face Spaces` — demo + deployment *(planned)*

## Dataset

**Kvasir-SEG** — 1,000 colonoscopy images with pixel-level polyp masks, annotated by a doctor and verified by a gastroenterologist. Loaded via `kagglehub` (`debeshjha1/kvasirseg`).

| Split | Images | Used for |
|---|---|---|
| train | 800 | training (from official `train.txt`) |
| dev | 80 | epoch / checkpoint selection (held out from official `train.txt`) |
| test | 120 | final report only, evaluated once (official `val.txt`) |

Box prompts are derived from the ground-truth masks (tight bounding box + 10px padding), simulating the box a human or detector would draw. During training the box edges are randomly jittered so the model doesn't rely on perfect boxes.

## Method (v2)

### 1. Ground truth in SAM's coordinate frame
SAM resizes each image so its **longest side is 1024** (keeping the aspect ratio), pads the bottom and right edges to 1024×1024, and predicts 256×256 masks *of that padded canvas*. The ground-truth mask goes through exactly the same resize + pad before being downsampled to 256×256. The notebook includes an explicit test: sending the target back through SAM's own `post_process_masks` must reproduce the original mask (round-trip Dice > 0.95).

### 2. Zero-shot baseline
A separate, untouched `facebook/sam-vit-base` instance, reported two ways:
- `multimask_output=False` (single mask)
- `multimask_output=True`, keeping the mask with the highest predicted IoU (stronger on ambiguous boxes)

### 3. Fine-tuning
- **LoRA** (`r=16`, `alpha=32`, dropout 0.1) on the image encoder's attention `qkv` and `proj` layers
- **Mask decoder fully trained** (`modules_to_save`); prompt encoder frozen
- Loss: Dice + BCE (computed in fp32)
- AdamW (LoRA lr 2e-4, decoder lr 5e-5, weight decay 0.01), 5% warmup + cosine decay, grad clipping at 1.0
- fp16 mixed precision, `batch_size=1` (T4 memory) with 4-step gradient accumulation
- Augmentation: horizontal/vertical flips + box jitter (training only)
- Up to 12 epochs; dev Dice checked every epoch, best checkpoint kept, early stopping (patience 3)

### 4. Checkpointing (Google Drive)
The notebook mounts Google Drive and keeps everything slow to recompute in `MyDrive/sam-lora-kvasir/`:

| Path | Contents | Written |
|---|---|---|
| `zero_shot.npz` | zero-shot baseline scores | once |
| `last/state.pt` | full training state: trainable weights, optimizer, LR schedule, grad scaler, RNG states, history | after every epoch (atomic write) |
| `best/` | PEFT adapter + mask decoder with the best dev Dice | when dev Dice improves |
| `test_results.npz` | per-image test Dice for all models | at the end |

If Colab disconnects, reconnect and **Run all**: the baseline loads from Drive and training resumes after the last finished epoch, so at most one epoch is lost. Set `FRESH_START = True` to start over.

### 5. Evaluation
Per-image Dice at original resolution on the 120-image test set: mean, **median**, std, min, number of failures (Dice < 0.5) and a per-image comparison with the stronger zero-shot baseline. The worst cases are visualized.

## Results

**v2:** *pending — rerun the notebook on a Colab T4 (roughly 1.5 h) and fill in.*

| Metric (test, n=120) | Zero-shot (single) | Zero-shot (best of 3) | LoRA + decoder |
|---|---|---|---|
| Mean Dice | | | |
| Median Dice | | | |
| Std | | | |
| Min | | | |
| # Dice < 0.5 | | | |

## v1 results and what went wrong

The first version reported:

| Metric | Zero-shot SAM | LoRA Fine-tuned SAM |
|---|---|---|
| Mean Dice | 0.7970 | 0.7103 |
| Median Dice | 0.9266 | 0.7556 |
| Std Dice | 0.2982 | 0.1584 |
| Min Dice | 0.0000 | 0.1869 |

LoRA made 99 of 120 images worse. At the time, I put this down to over-training, but the actual cause was a **pipeline bug**: the training targets were made with `mask.resize((256, 256))`, which squashes the whole mask into a square. SAM's 256×256 output instead follows the aspect-preserving, padded 1024×1024 frame, so on every non-square image the model was trained to predict a vertically stretched mask. Even a model that matched those targets perfectly would only reach about **0.68 Dice on a 1348×1070 image** and **0.78 on a 622×529 image** (near 1.0 only for square images). That cap matches the fine-tuned model's mean of 0.71.

Other issues fixed in v2:
- Only encoder `qkv` adapters were trained; the mask decoder was frozen.
- No box jitter or augmentation (always the exact same 10px box).
- No validation during training, no LR schedule, no checkpoint selection — and the only held-out set was also the reported one.
- Zero-shot baseline used only `multimask_output=False`.
- Notebook cells only worked when run out of order (`combo_loss` was used before it was defined).

Lesson: check that targets and predictions are in the same coordinate frame (a round-trip test through the model's own post-processing) before interpreting any training result.

## Limitations & Future Work

- Single dataset — may not generalize to other modalities (MRI, ultrasound, dermoscopy)
- Boxes come from the ground truth; a real system would get them from a detector or a user, so test-time performance with noisy boxes should be measured
- No hyperparameter sweep (rank, learning rates, which layers get LoRA)
- Boundary-aware loss not yet tried
- Gradio demo / HF Spaces deployment planned
