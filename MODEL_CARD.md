# MODEL_CARD.md — Group G31, training type A1 (QLoRA SFT)

## Adapter
| Item | Value |
| --- | --- |
| Download link (Google Drive, anyone with the link can view) | https://drive.google.com/drive/folders/1PJxNvNp9VwmX581ovFEABp7hYq0yzEua?usp=sharing |
| Contents | `adapter_config.json`, `adapter_model.safetensors`, tokenizer files |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from `harness/config.yaml`) |
| Method | QLoRA SFT (4-bit nf4, double quantisation), completion-only loss |
| Adapter hash (run manifest `adapter_hash`) | 3d8610c656a2 (identical in all A1 runs: six dev, two test) |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data --out data_sft.jsonl` on the train split, in the bot's exact prompt format |
| Number of SFT examples | 1851 (limit 2000) |
| Leakage check passed | `OK: no overlap with evaluation questions.` |

## Settings (match `harness/config.yaml`)
| Setting | Value |
| --- | --- |
| Epochs | 2 (464 optimiser steps) |
| LoRA r / alpha / dropout | 16 / 32 / 0.05, on q, k, v, o, gate, up, down projections |
| Learning rate (SFT) | 2e-4, cosine schedule |
| Batch | 1 per device x 8 gradient accumulation = effective 8 (notebook setting) |
| Max sequence length | 2048 |
| Seed | 13 (first seed in `config.yaml`) |

Two notes, both also in `DEVIATIONS.md`: the installed TRL version ignored `warmup_ratio` (so no warmup was applied), and the notebook cast weights for the T4 (fp16 base weights, fp32 LoRA weights) because the T4 cannot train in bf16. No fixed value from `config.yaml` was changed.

## How to reproduce
1. `python -m harness.build_sft_data --out data_sft.jsonl`, then `python -m harness.leakage_check data_sft.jsonl` (must print OK).
2. Open `notebooks/finetune_qlora.ipynb` in Colab with a T4 GPU, set `GROUP = "G31"` and `TRAIN_TYPE = "A1"`, and run sections 1 to 4 (skip section 5, which is DPO for A2). The training cell is the notebook's own, with the two precision fixes above.
3. Save `adapters/a1` and evaluate with `python -m harness.evaluate --group G31 --memory M0 --adapter A1 --adapter-path adapters/a1 --split dev --seed 13`. Evaluation needs `transformers>=4.56,<5` (see `DEVIATIONS.md`).

## Cost
| Item | Value |
| --- | --- |
| GPU | Tesla T4 (Google Colab free tier) |
| Training time (wall clock) | 251.5 minutes |
| GPU-hours | 4.19 |

## Training curve
![SFT training loss](sft_loss.png)

`sft_loss.png` (repository root). Logged loss fell from 0.69 at step 10 to 0.29 at step 40, about 0.18 at step 200 and 0.14 at step 460. The late values (0.07 to 0.19) are noisy rather than a clean downward line. Training loss alone does not show that answers improved; the practice-set results below do.

## Results on the practice (dev) set, mean of 3 seeds (13, 42, 2026)
| Version | Score | Accuracy | Citation F1 | Abstain F1 | Ungrounded rate |
| --- | --- | --- | --- | --- | --- |
| M0+A0 (baseline) | 62.0 | 0.650 | 0.515 | 0.614 | 0.08 |
| M0+A1 (training only) | 61.7 | 0.567 | 0.492 | 1.000 | 0.39 |
| M1+A0 (memory only) | 65.1 | 0.663 | 0.624 | 0.613 | 0.02 |
| M1+A1 (memory and training) | 79.4 | 0.727 | 0.796 | 1.000 | 0.12 |

Source: `summary_dev.txt` (`python -m harness.summarize --group G31 --split dev`) for score, accuracy, citation F1 and abstain F1; the ungrounded rate is the mean over the three seeds from the run manifests, shown in `dashboard/dashboard.html`.

On its own, training did not raise the score (61.7 against 62.0 for the baseline, within seed noise): it made refusal perfect on the T5 questions (abstain F1 1.00) but lowered accuracy and made the model cite documents it was never shown far more often. Combined with M1 memory the score rose by 17 points.

## Secret test (behaviour only; no gold answers are available to us)
Only some of the planned test runs finished (see `DEVIATIONS.md`). Final turn of 20 conversations per type, percent of conversations:

| Version (seed 13) | T3 abstains | T4 abstains | T3 cites unseen | T4 cites unseen | T5 abstains |
| --- | --- | --- | --- | --- | --- |
| M0+A0 | 70 | 75 | 15 | 30 | 100 |
| M0+A1 | 0 | 0 | 90 | 100 | 100 |
| M1+A1 | 0 | 0 | 15 | 60 | 100 |

"Cites unseen" means the answer cites a document that was neither retrieved nor in memory. The trained model never abstains on the memory-dependent types and often cites documents it was not shown; this repeats the dev-set pattern. Correctness is scored by the instructor.

## Known failure cases (from `ERRORS.csv`)
1. **`DEV-T4-0075` turn 5, M0+A1, seed 42 (E3, secondary E5).** The section named in turn 1 had left the 2-turn window. Instead of refusing, the model invented an answer about CPC-120 and cited it; `cite_check` flagged it. The base model (M0+A0, seed 13) refused the same question.
2. **`DEV-T2-0027` turn 1, M0+A1 and M1+A1, seed 42 (E1).** Right judgment cited, but the answer is a short template ("The court considered PPC-409, PPC-420.") that lists one wrong provision and misses two of the three gold ones.
3. **`DEV-T3-0054` turn 5, M0+A1, seed 13 (E4, secondary E3).** The window carried the assistant's own invented claim that PPC-361 is "Qatl i khata" and the model repeated it with full confidence. Gold is PPC-124A.
4. **`DEV-T4-0073` turn 4, M0+A1, seed 42 (E5, secondary E1).** The answer text is the right 1972 amendment note but is attributed to section 120A and cites PPC-120A, which was not retrieved.
5. **Template leakage.** The training data teaches short fixed answer forms. In some turns (for example the window text of `DEV-T4-0064`) a court-outcome template ("The court's decision: set aside.") appears on a question about something else.
6. **`DEV-T2-0034`, `DEV-T2-0036` (E1).** Wrong court outcome ("allowed", "acquitted" instead of "dismissed", "set aside"). For `DEV-T2-0034` the base model is also wrong (it also says the appeal was allowed), so retrieval of the outcome chunk is a likely cause, not only the adapter.

Overall pattern: the fine-tuned model is more decisive. It refuses correctly when the question is clearly out of scope, but when memory or retrieval fails it tends to produce a confident, fabricated answer rather than say it is not sure.