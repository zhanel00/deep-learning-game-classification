# Post-hoc experiment: all compared models on the test set

Written on 2026-12-20, **before any test inference of this experiment**, after the single official test evaluation
(`docs/TEST_PROTOCOL.md`, tag `test-set-v1`) and the post-hoc HSR experiment (`docs/POSTHOC_HSR_PROTOCOL.md`).

## Question
Does the ranking of the compared models on phone **dev** hold on the frozen phone **test** set? In particular, would a
model that was worse than ConvNeXt-T on dev have been better on test?

## Rules fixed in advance
1. **v3 ConvNeXt-T stays the official final model** whatever this shows. Nothing in the model choice, T, τ, the data
   or the reported official test numbers (0.710 all / 0.702 clean) changes.
2. **Models** (the comparison setups of `results/models/results.csv`, split v2, the learning rate chosen on web val,
   weights frozen; sha256 prefixes of `model.pt`):

   | setup | runs | sha256 (first 16 hex) s0 / s1 / s2 |
   |---|---|---|
   | ConvNeXt-T | `cmp_convnext_tiny_lr0.0001_s0..2` | 2f5a121f8c714da2 / 27f322b30852b972 / 3028b974a0e4a65a |
   | RegNetY-3.2GF | `cmp_regnet_y_3_2gf_lr0.0003_s0..2` | 79b4966d78a6e47b / daeeca1277fd6a4d / 11fddaa115fb425c |
   | ResNet-50 | `cmp_resnet50_lr0.0003_s0..2` | 6cd74d88de87f949 / e18101e411c9d000 / e74c97d7c4f02b1a |
   | DINOv2 ViT-S/14 | `cmp_dinov2_vits14_lr3e-05_s0..2` | e4bcf375ec673f38 / 372a3cd93207948b / f2aa56c7323cbc2e |
   | Swin-T | `cmp_swin_t_lr0.0001_s0..2` | 3411e89e3cb789b8 / 570918cfd26bf640 / a4982a633a9f54d8 |
   | EffNetV2-S | `cmp_efficientnet_v2_s_lr0.0001_s0..2` | 09fc46e613490cfe / ace38aef574d6875 / 17848043816fa1dd |
   | ViT-B/16 | `cmp_vit_b_16_lr0.0001_s0..2` | b64a7c7186deeb39 / b501812c0ab4f074 / 609753e3f9396b58 |
   | ResNet-18 scratch (30 ep) | `cmp_scratch_resnet18_lr0.001_s0..2` | 0ba414c3bbdf4ea4 / 22ca22e58193e975 / c7a4fea71b189e6a |
   | CLIP ViT-B/16 linear probe | `cmp_clip_linprobe_s0` (1 run) | no saved classifier: refit with the saved C = 30 on the same split-v2 train features (deterministic); accepted only if it reproduces the saved dev predictions |
   | CLIP ViT-B/16 zero-shot | `cmp_clip_zeroshot_s0` (1 run) | no trained weights (OpenAI CLIP + the 4 saved prompt templates) |

   v3 (the official model, split v3) is shown for context from its **saved** official test predictions; it is not
   re-scored. The like-for-like reference for all Δ is **cmp ConvNeXt-T** (same split v2 as the other setups).
3. **Preprocessing:** exactly what each model used in the comparison (corner mask, Resize 256 / CenterCrop 224,
   ImageNet normalisation; CLIP: its own preprocessing after the corner mask). No temperature, no τ: raw argmax.
4. **Metrics:** macro-F1 on the 326 test photos of the 11 games and on the clean subset (291, without the scenes shared
   with dev), mean ± std over seeds; 95 % group-bootstrap CI over capture bursts (same procedure and seed as the
   official evaluation); paired Δ vs cmp ConvNeXt-T with its bootstrap CI; per-class test recall;
   Spearman rank correlation between the dev and test macro-F1 of the 10 setups.
5. **One run.** The per-photo predictions are saved to `C:/dssc/private/test/posthoc_models/`; the notebook refuses to
   score test again if they exist (unless an explicit recompute flag, which must reproduce them).
6. The results are reported as **post-hoc / reference only**. They cannot change the model choice.
