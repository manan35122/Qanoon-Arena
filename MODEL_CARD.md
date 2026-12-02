# MODEL_CARD.md — Group G31, training type A1 (QLoRA SFT)

## Adapter
| Item | Value |
| --- | --- |
| Download link (Google Drive, anyone with the link can view) | https://drive.google.com/drive/u/1/folders/1PJxNvNp9VwmX581ovFEABp7hYq0yzEua |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml) |
| Method | QLoRA SFT (4-bit nf4, double quantisation), completion-only loss |
| Adapter hash (run manifest `adapter_hash`) | 3d8610c656 (same on all six A1 runs) |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data --out data_sft.jsonl` on the train split |
| Number of SFT examples | 1851 (limit 2000) |
| Leakage check passed | `OK: no overlap with evaluation questions.` |

## Settings (match harness/config.yaml)
| Setting | Value |
| --- | --- |
| Epochs | 2 (464 optimiser steps) |
| LoRA r / alpha / dropout | 16 / 32 / 0.05, on q, k, v, o, gate, up, down projections |
| Learning rate (SFT) | 2e-4, cosine schedule |
| Batch | 1 per device x 8 gradient accumulation = effective 8 |
| Max sequence length | 2048 |
| Seed | 13 (first seed in config.yaml) |

Two notes, both also in DEVIATIONS.md: the installed TRL version ignored `warmup_ratio` (so no warmup was applied), and the notebook cast weights for the T4 (fp16 base weights, fp32 LoRA weights) because the T4 cannot train in bf16.

## Cost
| Item | Value |
| --- | --- |
| GPU | Tesla T4 (Google Colab free tier) |
| Training time (wall clock) | 251.5 minutes |
| GPU-hours | 4.19 |

## Training curve
`sft_loss.png` (in the repository root). Logged loss fell from 0.69 at step 10 to 0.29 at step 40, about 0.18 at step 200 and 0.14 at step 460. The late values (0.07 to 0.19) are noisy rather than a clean downward line. Training loss alone does not show that answers improved; the practice-set results below do.

## Results on the practice (dev) set, mean of 3 seeds (13, 42, 2026)
| Version | Score | Accuracy | Citation F1 | Abstain F1 | Ungrounded rate |
| --- | --- | --- | --- | --- | --- |
| M0+A0 (baseline) | 62.0 | 0.650 | 0.515 | 0.614 | 0.08 |
| M0+A1 (training only) | 61.7 | 0.567 | 0.492 | 1.000 | 0.39 |
| M1+A0 (memory only) | 65.1 | 0.663 | 0.624 | 0.613 | 0.02 |
| M1+A1 (memory and training) | 79.4 | 0.727 | 0.796 | 1.000 | 0.12 |

Source: `summary_dev.txt` (`python -m harness.summarize --group G31 --split dev`). On its own, training did not raise the score (61.7 against 62.0 for the baseline, within seed noise): it made refusal perfect on the T5 questions (abstain F1 1.00) but lowered accuracy and made the model cite documents it was never shown far more often. Combined with M1 memory the score rose by 17 points.

## Known failure cases (from ERRORS.csv)
1. **`DEV-T4-0075` turn 5, M0+A1, seed 42 (E3, secondary E5).** The section named in turn 1 had left the 2-turn window. Instead of refusing, the model invented an answer about CPC-120 and cited it; `cite_check` flagged it. The same turn under A0 refused.
2. **`DEV-T2-0027` turn 1, M0+A1 and M1+A1 (E1).** Right judgment cited, but the answer is a short template ("The court considered PPC-409, PPC-420.") that lists one wrong provision and misses two of the three gold ones.
3. **`DEV-T3-0054` turn 5, M0+A1, seed 13 (E4).** The window carried the assistant's own invented claim that PPC-361 is "Qatl i khata" and the model repeated it with full confidence. Gold is PPC-124A.
4. **`DEV-T4-0073` turn 4, M0+A1, seed 42 (E5).** The answer text is the right 1972 amendment note but is attributed to section 120A and cites PPC-120A, which was not retrieved.
5. **Template leakage.** The training data teaches short fixed answer forms. In some turns (for example the window text of `DEV-T4-0064`) a court-outcome template ("The court's decision: set aside.") appears on a question about something else.
6. **`DEV-T2-0034`, `DEV-T2-0036` (E1).** Wrong court outcome ("allowed", "acquitted" instead of "dismissed", "set aside"). The same wrong answers occur without training for one of them, so retrieval of the outcome chunk is a likely cause, not only the adapter.

Overall pattern: the fine-tuned model is more decisive. It refuses correctly when the question is clearly out of scope, but when memory or retrieval fails it tends to produce a confident, fabricated answer rather than say it is not sure.
