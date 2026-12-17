# Deepfake Image Detection — 3-Branch Forensic Ensemble

Detects whether an image is a real photo or AI-generated (fake). Built for the **DeepFake Challenge (image track)** of the initiative *مبادرة سمو الأمير د. فيصل بن مشعل لتعزيز الموثوقية الرقمية* (Prince Dr. Faisal bin Mishaal Initiative for Digital Reliability).

**Team:** تبيان (Tibyan) · **Final version: v7** — `inference.py` + `fx_common.py` + `weights/`.

---

## Dataset

Organizers' dataset (`deepfake-challenge/images`, S3):

| Split | Real | Fake | Notes |
|---|---|---|---|
| train | 6,125 (ImageNet) | 6,125 | 7 generators × 875 |
| val | 1,312 | 1,312 | seen generators only |
| hidden test | ~half | ~half (5,116 PNG total) | contains an **unseen** generator |

**Seen / unseen protocol (6 seen + 1 unseen):**
- The 7 known generators in the data are ADM, BigGAN, VQDM, glide, stable_diffusion_v_1_4, stable_diffusion_v_1_5, wukong.
- Evaluation uses **6 generators as seen + 1 held out as the unseen-test generator**; the standard holdout is **VQDM**, and the hidden test adds a truly unseen generator on top.
- v7 strengthens this to **7-fold LOGO**: each of the 7 generators is held out once (6 seen / 1 unseen per fold), so every temperature, weight and threshold is chosen on a generator the model never saw.
- Raw files are mixed sizes/formats; dedup + leak purge is applied before training.

---

## Models used — quick examples

| Model / branch | What it does (one example) |
|---|---|
| **CLIP ViT-L/14** (Branch A) | Image → 768-d embedding. Example: a "dog on grass" and an AI dog sit in different regions of CLIP's semantic space; the frozen probe learns that gap. |
| **DINOv2 ViT-L/14** (Branch A) | Image → 1024-d self-supervised visual feature. Example: catches unnatural fur edges and lighting that CLIP's language-aligned space misses. Concatenated with CLIP → 1792-d → cosine MLP → fake score. |
| **ConvNeXt-Large @384** (Branch B) | Fine-tuned on 384 px crops. Example: an SD image's upsampling leaves a slightly too-smooth texture on full-res edges — ConvNeXt learns that local texture cue. |
| **SRM filters + 2D-FFT** (Branch C) | SRM kernels subtract neighbours to expose pixel-noise residuals; FFT shows periodic peaks. Example: a 2×2 upsampling grid invisible to the eye appears as bright dots in the spectrum. Sent to ConvNeXt-Base + small CNN. |
| **Ensemble (v7)** | Example: calibrated probs A=0.62, B=0.58, C=0.55 → `0.40·0.62 + 0.25·0.58 + 0.35·0.55 = 0.586` ≥ 0.355 → **fake**. |

---

## Results (v7)

Validation metric = `0.40·F1 + 0.25·Acc + 0.20·Prec + 0.15·Rec` (fake = positive).
Unseen-generator numbers are 7-fold **Leave-One-Generator-Out (LOGO)** — the test generator is never seen.

| Metric | Score |
|---|---|
| Pooled LOGO score (unseen generators) | **0.9807** |
| Pooled LOGO F1 / Acc / Prec / Rec | 0.9806 / 0.9806 / 0.9815 / 0.9797 |
| Pooled LOGO AUC | 0.9978 |
| Worst unseen generator (ADM) | score 0.9587, F1 0.9573 |
| Official val (seen generators, sanity check) | 0.9925, AUC 0.9999 |
| Package size | 1.19 GB (limit 2.0 GB) |

## How it works

Three complementary branches, each run with 3-view TTA, temperature-calibrated, then fused:

| Branch | Sees | Model | Input |
|---|---|---|---|
| **A** semantic probe | global "looks generated" cues | frozen CLIP ViT-L/14 + DINOv2 ViT-L/14 → cosine MLP | six 224 px crops |
| **B** spatial | high-res local texture | ConvNeXt-Large @384, fine-tuned | unresized 384 crops |
| **C** noise / frequency | pixel-noise residuals + spectral periodicity | SRM bank → ConvNeXt-Base ‖ 2D-FFT → small CNN | unresized 384 crops |

Fusion: weights **A 0.40 · B 0.25 · C 0.35**, threshold **0.355**.

Anti-shortcut design:
- pixel-hash + dHash deduplication and train→val leak purge;
- reflection-padding shortcut breaker in training (random shrinking before padding);
- no filename, metadata, format, or EXIF features; symmetric augmentations for real and fake;
- generator-balanced training batches, so no single generator dominates;
- threshold 0.355 picked by the LOGO objective (30% weight on the worst held-out generator), so an unseen generator is not over-rejected.

## Quick start

```bash
python inference.py --input-dir path/to/images --output predictions.csv
```

- Writes `id,prediction` (1 = fake, 0 = real), one row per file.
- Runs **offline**; only `torch`, `numpy`, `Pillow` + files in `weights/`.
- Corrupt or odd files still get a row (fallback label 0); grayscale/RGBA/palette are converted, tiny images reflect-padded.
- `--weights-dir` defaults to `./weights`. `weights/ensemble_config.json` holds temperatures, weights, threshold and crop settings.

## Project layout

```
CV project/
├── inference.py                # offline evaluator entry point
├── fx_common.py                # preprocessing, architectures, calibration, ensemble
├── requirements.txt            # no extra packages
├── weights/
│   ├── ensemble_config.json
│   ├── branch_a_backbone_int8.pt   # CLIP-L + DINOv2-L, int8 weight-only
│   ├── branch_a_head_s0..s2.pt     # 3 cosine probes
│   ├── branch_b.pt                 # ConvNeXt-L
│   └── branch_c.pt                 # SRM + FFT model
└── Notebooks/
    ├── v1_sp1_dinov2b_baseline.ipynb
    ├── v6_clipL_dinov2L_generator_balanced.ipynb
    └── v7_forensic_ensemble_final.ipynb
```

## Notebook versions — comparison

Only notebooks v1, v6 and v7 were archived locally. Versions v2–v5 ran inside SageMaker; their outcomes are recorded in the notes of v6. Metrics use each version's own validation protocol, so **compare trends, not exact values**.

| Version | Main change | Backbone / model | Threshold | Unseen validation | Size | Status |
|---|---|---|---|---|---|---|
| **v1** (`sp1`) | Fast CPU-safe baseline | DINOv2-B/14, cached features, MLP head | 0.05 | mean_unseen **0.9256** (ADM 0.7919, VQDM 0.9687) | 0.18 GB ckpt / 229 MB pkg | Submission 1 |
| **v2** | Threshold allows 2.8% FPR | CLIP-L + DINOv2-L | — | Leaderboard recall **94.6%** | — | Submitted |
| **v4** | Threshold too strict (1.41% FPR) | CLIP-L + DINOv2-L | — | Leaderboard **95.70** (P 98.5, R 92.65); local mean_unseen 0.956 | — | Submitted |
| **v5** | Generator-balanced sampling (approx. equal weights) | CLIP-L + DINOv2-L | — | — | — | Experiment |
| **v6** | Explicit two-stage generator-balanced sampler, pixel-artifact branch, strong aug, 5-head option, min 3% FPR | CLIP-L + DINOv2-L native crops | 0.0325 | seen 0.9980, VQDM 0.9984, mean_unseen **0.9940** | 1.22 GB ckpt | Experiment |
| **v7** | 3-branch ensemble (semantic + spatial + noise/frequency), 7-fold LOGO calibration, int8 compressed Branch A, bundled offline inference | CLIP-L + DINOv2-L + ConvNeXt-L + SRM/FFT | 0.355 | pooled LOGO **0.9807**, worst generator ADM 0.9587; official val 0.9925 | 1.19 GB pkg | Final (Submission 3) |

**Takeaways**
- v1 was small and fast but weak on generators it had never seen (ADM 0.79).
- Larger dual-foundation features + threshold tuning fixed recall on the leaderboard (v2 → v4: 94.6%).
- v6 pushed held-out scores highest with one architecture family, but its unseen metric is a lighter protocol and the model is a single point of failure.
- v7 trades a little single-model score for robustness: three independent views, calibrated on held-out generators, worst-case generator still at 0.9587.

## AWS and training

- All model training ran **inside AWS**: SageMaker AI PyTorch jobs launched from the notebooks (`sagemaker.pytorch.PyTorch`), datasets and model artifacts in S3, job metrics tracked in SageMaker.
- v1 job: `ml.g4dn.xlarge`, cached DINOv2-B features (~20–30 min).
- v7 pipeline: `ml.g5.4xlarge` GPU notebook; data engineering, Branch A features, Branch B (7 LOGO folds + final), Branch C, calibration. Stages cache to `WORK/cache` and `WORK/ckpt`, so runs resume after restart.
- Team training completed: **AWS SageMaker AI Workshop** and **AWS Foundations Workshop** (labs and more).
- Model artifacts were exported and the final package (`submission.tar.gz`) was checked and submitted from the SageMaker notebook environment.

## Hackathon

This project is the team's entry to the **DeepFake challenge** under *مبادرة سمو الأمير د. فيصل بن مشعل لتعزيز الموثوقية الرقمية* (Prince Dr. Faisal bin Mishaal bin Abdulaziz Chair for Artificial Intelligence, Qassim University). See the Arabic brief: [`HACKATHON_AR.md`](HACKATHON_AR.md).

## Notes

- Hidden-test scores are not recorded in the notebooks.
- The model is tuned for GPU inference; CPU-only runs are slow (a GPU is expected by the evaluator).
- v2–v5 notebooks are not in this folder; see the v6 notebook for the recorded history.
