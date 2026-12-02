# DEVIATIONS.md — Group G31

No fixed value in `harness/config.yaml` was changed, and nothing in `harness/` was edited (the CI check "harness is unchanged" passes on every push). The rows below are differences in environment, training procedure and completeness that we report so the results can be judged correctly.

## Changes and differences

| Date | What we changed or what differs | Why | Which results it affects |
| --- | --- | --- | --- |
| 27-28 Nov 2026 | In the training notebook, the base weights were cast from bf16 to fp16 and the trainable LoRA weights to fp32. All training numbers from `config.yaml` were unchanged: 2 epochs, r 16, alpha 32, dropout 0.05, learning rate 2e-4, max length 2048, 1851 examples. | The T4 has no usable bf16. The first attempt crashed in the fp16 gradient scaler with `NotImplementedError: ... not implemented for 'BFloat16'`. | The A1 adapter (`adapter_hash` 3d8610c656) and so every A1 run. |
| 27-28 Nov 2026 | The installed TRL version ignored `warmup_ratio=0.03`, so no learning-rate warmup was applied (cosine schedule only). | The notebook's argument filter dropped the setting (printed: `this TRL version ignores ['warmup_ratio']`). | The A1 adapter. |
| 28 Nov - 2 Dec 2026 | All evaluation runs used `transformers` pinned to `>=4.56,<5` (4.57.6). Training ran under the default Colab install (transformers 5.x). | With transformers 5.x, `apply_chat_template(..., return_tensors="pt")` returns a dict-like object and `harness/backends.py` fails on `ids.shape` (AttributeError). We cannot edit `harness/`, so we pinned the library. `requirements.txt` only says `transformers>=4.51`. | Every dev and test run. The adapter loaded and ran correctly under 4.57.6. |
| 28 Nov - 2 Dec 2026 | Runs were produced in several Colab notebooks on different accounts, each with one Tesla T4, using the Drive-hosted adapter. | The free GPU quota of each account ran out. | None expected. `config_hash`, `prompt_hash` and `corpus_hash` are identical in all 12 dev and all 5 test run manifests, and `adapter_hash` is identical (3d8610c656) in every A1 run. Checked with a script over `results/*.json`. |
| 29 Nov 2026 | M1 writes its summary with the LoRA adapter disabled (`disable_adapter()`), so M1+A0 and M1+A1 use the same summary writer. | The adapter was trained to answer in the JSON answer format, which would leak into summaries. | M1+A1 versus M1+A0. This is a design choice, described in `MEMORY.md`. |
| 29 Nov 2026 | `agent/cite_check.py` was extended with a `not_in_corpus` flag after the dev runs. The 12 dev runs used the starter version (flag `ungrounded` only); the test runs used the extended version. | Step 4 asks for a citation checker. | None on answers or scores: both versions only flag and never change an answer. Dev traces simply have no `not_in_corpus` field. |
| 30 Nov - 2 Dec 2026 | **Secret test: 5 of 12 runs completed** (M0+A0 seeds 13 and 42; M1+A0, M0+A1 and M1+A1 at seed 13). **Not run:** M0+A0 seed 2026; M1+A0 seeds 42 and 2026; M0+A1 seeds 42 and 2026; M1+A1 seeds 42 and 2026. | The free GPU quota on all our accounts ran out (about 24 T4-hours used in total; one M0 test run takes about 2.4 h and one M1 run about 3.8 h). Two further test runs were interrupted before finishing and were discarded; no partial file was kept or submitted. | The secret-test comparison of versions. The secret questions have no gold answers, so we report only behaviour measured from the answer files. |
| 2 Dec 2026 | **The memory-size experiment (summary cap) was not run.** | No GPU time was left. Instead, the paper reports a diagnostic from the existing dev traces: of 723 memory writes in the three M1+A1 dev runs, 36.5% of summaries exceed 40 tokens, 8.6% exceed 60 and none exceed 100. This is not a measured effect on the score. | Step 5 memory experiment. The dev results (4 versions x 3 seeds) are complete. |

## Completeness summary

| Item | Status |
| --- | --- |
| Dev set, 4 versions x 3 seeds (13, 42, 2026) | Complete (12 of 12) |
| Secret test | 5 of 12 runs (listed above) |
| Memory-size experiment | Not run |
| `ERRORS.csv` | 60 labelled mistakes, 15 per version, from dev traces |

## Reporting notes (not deviations)

- The harness counts only the answer call in `tokens_in` and `tokens_out`. M1 also calls the model for a summary on most turns (185 of 241 turns in the dev traces), which is not in those totals. It is visible in latency, and the paper estimates the extra tokens.
- `agent/cite_check.py` is flag-only, so all four versions are scored the same way.
- The practice-set "correct" rule is a keyword substring match. One of 80 gold dev turns (`DEV-T3-0041`, keyword `86` inside `1860`) was credited by accident, equally for all versions.
- The 60 turns in `ERRORS.csv` were picked to cover all versions and error types, so their counts show kinds of failure, not error rates.
- The memory-experiment folders and scratch scripts used during development are not part of the submission.