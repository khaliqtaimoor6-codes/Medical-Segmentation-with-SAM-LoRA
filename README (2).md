# Medical Image Segmentation with SAM + LoRA

Fine-tuning Meta's Segment Anything Model (SAM) on the Kvasir-SEG polyp segmentation dataset using Low-Rank Adaptation (LoRA), to study how a natural-image foundation model transfers to the medical imaging domain — and whether parameter-efficient fine-tuning can close that gap.

## Project Overview

SAM was trained on ~1 billion masks from natural photographs. Medical images (endoscopy, in this case) look nothing like natural images — low contrast, ambiguous boundaries, no crisp "object" edges. This project measures that domain gap directly, then attempts to close it using LoRA: freezing 99%+ of SAM's weights and training only small injected adapter matrices in the attention layers of the image encoder.

**Core question:** Can a foundation model be adapted to a new domain by training <1% of its parameters, and what does that adaptation actually change about its behavior?

## Tech Stack

- `transformers` — SAM model + processor
- `peft` — LoRA wrapping
- `datasets` / `kagglehub` — data loading
- `torch` (`autocast`, `GradScaler`) — mixed-precision training
- `Gradio` — demo interface *(planned)*
- `Hugging Face Spaces` — deployment *(planned)*

## Dataset

**Kvasir-SEG** — 1,000 colonoscopy images with pixel-level polyp segmentation masks, manually annotated by a doctor and verified by a gastroenterologist. Loaded via `kagglehub` (`debeshjha1/kvasirseg`).

- Official split used: 880 train / 120 validation
- Box prompts derived programmatically from ground-truth masks (tightest bounding rectangle + 10px padding) — simulating the box a human/detector would draw

## Method

### 1. Baseline — Zero-shot SAM
Ran frozen, untrained `facebook/sam-vit-base` on validation images using box prompts derived from ground truth. No training involved — this measures out-of-the-box domain transfer.

### 2. LoRA Fine-Tuning
- **Target modules:** `qkv` (fused query-key-value projection) in the SAM image encoder's attention layers
- **Rank (`r`):** 8
- **`lora_alpha`:** 16
- **`lora_dropout`:** 0.1
- **Trainable parameters:** 294,912 / 94,030,640 (**0.31%**)
- **Loss:** combined Dice loss + Binary Cross-Entropy (BCE), to handle severe foreground/background class imbalance
- **Optimizer:** AdamW, `lr=1e-4`
- **Precision:** fp16 mixed precision (`autocast` + `GradScaler`), `batch_size=1` (required due to SAM's memory-heavy relative-position attention on a T4 GPU)
- **Epochs:** 10

### 3. Evaluation
Dice coefficient computed per validation image (never seen during training), for both the zero-shot baseline and the LoRA fine-tuned model, on the same 120-image validation set.

## Sanity Checks Performed

Before trusting any result, each stage of the pipeline was verified independently:

- Visual verification of box prompts against source images (mask → box derivation) across multiple samples
- Overfitting test: trained on a 20-image subset for 5 epochs, confirmed loss decreased monotonically (0.8116 → 0.6858) before running the full training job
- Confirmed LoRA actually attached to the intended layers via `print_trainable_parameters()` and by inspecting `named_parameters()` for `requires_grad=True` entries
- Caught and fixed a bug where the "baseline" model was accidentally the same in-place-wrapped object as the LoRA model (`get_peft_model` modifies submodules in place) — re-ran baseline with a genuinely separate model instance

## Results

| Metric | Zero-shot SAM | LoRA Fine-tuned SAM |
|---|---|---|
| Mean Dice | 0.7970 | 0.7103 |
| Std Dice | 0.2982 | 0.1584 |
| Min Dice | 0.0000 | 0.1869 |
| Max Dice | 0.9875 | 0.9681 |

**Training loss curve (10 epochs, full 880-image train set):**
0.5069 → 0.3221 → 0.2619 → 0.2290 → 0.2028 → 0.1879 → 0.1760 → 0.1600 → 0.1459 → 0.1401

### Key observations

- Zero-shot SAM had a **catastrophic failure case** (Dice = 0.0000) on at least one validation image — inspected manually and confirmed as a genuine model failure, not a data/pipeline bug (ground truth had 70,923 polyp pixels; SAM predicted only 157, with a low self-reported confidence of 0.45 IoU).
- LoRA fine-tuning **eliminated catastrophic failures** — worst case improved from 0.00 to 0.19.
- LoRA fine-tuning nearly **halved the variance** across images (std: 0.2982 → 0.1584), indicating more consistent, reliable predictions.
- Mean Dice **decreased slightly** post fine-tuning (0.7970 → 0.7103) — fine-tuning traded a small amount of average-case performance for substantially improved worst-case reliability and consistency.

## Repository / Notebook Structure

```
1. Environment setup & package installation
2. SAM zero-shot inference sanity check (single image, box prompt)
3. Kvasir-SEG loading (kagglehub) + image/mask verification
4. mask_to_box(): ground-truth mask → bounding box prompt (with visual verification)
5. Zero-shot baseline evaluation (Dice score, distribution across samples)
6. LoRA setup (peft) + trainable parameter verification
7. KvasirSAMDataset (PyTorch Dataset) + DataLoader
8. Dice + BCE combo loss
9. Training loop (fp16, batch_size=1) + overfitting sanity check
10. Full training run (10 epochs, 880 images)
11. Final evaluation: LoRA model vs. independent zero-shot baseline on validation set
```

## Limitations & Future Work

- Single dataset (Kvasir-SEG) — results may not generalize to other medical imaging modalities (MRI, ultrasound, dermoscopy)
- `batch_size=1` was a hardware constraint (free-tier T4 GPU), not a design choice — larger batches may train more stably
- Only 10 epochs / one hyperparameter configuration tested (`r=8`, `lr=1e-4`) — a sweep over rank, learning rate, and epoch count was not performed
- Boundary loss (mentioned in original project scope) was not yet incorporated — could improve edge-quality on cases with diffuse tissue boundaries
- No Gradio demo / HF Spaces deployment yet — planned next step

## Conclusion

This project set out to test whether SAM, a foundation model trained entirely on natural images, could be meaningfully adapted to a medical imaging domain (colonoscopy polyp segmentation) by fine-tuning less than 1% of its parameters using LoRA.

The aggregate numbers alone (mean 0.797 → 0.710, std 0.298 → 0.158) initially suggested a reasonable trade-off: a small average cost for a much more consistent model. A per-image breakdown told a more precise and less flattering story. LoRA fine-tuning improved only 21 of 120 validation images (17.5%) and made 99 (82.5%) worse — the "improved consistency" was not a broad effect, it was driven by fixing a small number of severe zero-shot failures. This is confirmed by the median: zero-shot's median Dice (0.927) was far above its mean (0.797), meaning most zero-shot predictions were already excellent and a handful of bad failures dragged the mean down. Under LoRA, the median dropped to 0.756 — a 0.171 loss, nearly double the drop in the mean. In plain terms: **the typical image, which zero-shot already handled very well, got meaningfully worse after fine-tuning**, while a small number of previously catastrophic images (including one at Dice = 0.000) were pulled up to a merely-mediocre level (worst case improved to 0.187).

The honest conclusion is that this fine-tuning run **traded away strong majority-case performance to repair a small number of severe outliers**, rather than uniformly improving the model. Zero-shot SAM's catastrophic case was a genuine domain-shift failure — the model's own confidence score (IoU ≈ 0.45) showed it was uncertain, yet it still produced a near-empty mask on a real, sizeable polyp. LoRA training clearly reduced that specific brittleness. But training loss was still decreasing steadily through epoch 10 (0.14 and falling), suggesting the adapters were pushed further than the majority of "easy" cases could tolerate before the run was stopped — a sign of a mismatched training schedule, not a fundamental limitation of LoRA or SAM.

Practically, neither model is a strict upgrade over the other at this configuration. Zero-shot SAM should be preferred if average mask precision on typical cases matters most and occasional total failures can be caught by a human reviewer. The LoRA model would only be preferable in a narrow setting where avoiding complete misses is the single overriding priority, regardless of degraded precision elsewhere — and even then, an 82.5% regression rate on other cases is a real cost that would need to be weighed carefully, not glossed over.

The clear next step, before any deployment claim, is to **not treat this as the final result** — the training run was not tuned, only run once. Priorities for a follow-up: a much shorter run (or lower learning rate) evaluated at multiple checkpoints (e.g., after epochs 2, 4, 6) to find where the failure-case fix happens without yet damaging the majority-case performance; a small rank/learning-rate sweep; and re-running this same per-image, median-aware analysis at each checkpoint, since this project's clearest lesson was that summary statistics alone (mean, std) concealed the real behavior of the model until the per-image comparison was actually run.
