# QanoonArena — Group G31 (AI-4016 Assignment 3)

A LangGraph legal chatbot for Pakistani law (seven Acts and Sindh High Court judgments). Group G31 has one member and drew **M1 (rolling summary memory)** and **A1 (QLoRA SFT)**. We compare four versions against the baseline: M0+A0, M1+A0, M0+A1 and M1+A1, all on `Qwen/Qwen3-4B-Instruct-2507`.

> **Not legal advice.** This is a student research prototype. The law documents in `harness/corpus/` are for this course only; keep this repository private.

## Results in one table

Practice (dev) set, 100 conversations, mean of seeds 13, 42, 2026, 95% bootstrap CI (from `summary_dev.txt`):

| Version | Score | Accuracy | Citation F1 | Abstain F1 | Memory recall |
| --- | --- | --- | --- | --- | --- |
| M0+A0 (baseline) | 62.00 [54.81, 69.33] | 0.65 | 0.52 | 0.61 | 0.32 |
| M1+A0 (memory only) | 65.14 [57.48, 73.53] | 0.66 | 0.62 | 0.61 | 0.35 |
| M0+A1 (training only) | 61.66 [56.24, 66.74] | 0.57 | 0.49 | 1.00 | 0.13 |
| M1+A1 (both) | **79.35** [73.37, 85.51] | 0.73 | 0.80 | 1.00 | 0.53 |

Memory alone adds about 3 points, training alone adds nothing, both together add about 17: the effects reinforce each other. Details, error analysis and limitations are in the report.

**Secret test:** 5 of the 12 planned runs finished (M0+A0 seeds 13 and 42; M1+A0, M0+A1 and M1+A1 at seed 13) because free GPU quota ran out. The secret questions have no public gold answers, so only the instructor scores them. See `DEVIATIONS.md`.

**Memory-size experiment** (M1+A1, dev, seed 13): summary cap 40 tokens scored 79.90, cap 100 scored 79.18, default cap 200 scored 79.18. Differences are within seed noise.

## Adapter

QLoRA adapter (hash `3d8610c656a2`), 1,851 SFT examples, 2 epochs, 251.5 minutes on a Tesla T4:
https://drive.google.com/drive/folders/1PJxNvNp9VwmX581ovFEABp7hYq0yzEua?usp=sharing
Training details, loss curve and failure cases: `MODEL_CARD.md`. The weights are not in this repository.

## Repository map

| Path | What it is |
| --- | --- |
| `agent/` | Our code: `memory/m1_summary.py` (M1), `cite_check.py` (flag-only citation monitor), `graph.py` (starter graph, unchanged) |
| `harness/` | Fixed starter code and data. **Unchanged.** |
| `contrib/G31.jsonl`, `review/G31.csv` | Step 1: our test questions and the peer review |
| `MEMORY.md` | Step 2: memory rules and three example conversations |
| `MODEL_CARD.md`, `notebooks/finetune_qlora.ipynb`, `sft_loss.png` | Step 3: training |
| `results/` | Every run, unchanged: 12 dev runs (4 versions x 3 seeds) and 5 secret-test runs; `accepted_smoke.json` is the CI reference score |
| `traces/` | Full traces of every run |
| `submission/` | `G31_traces_dev.jsonl.gz` and `G31_traces_test.jsonl.gz`, checked by `harness.trace_export` |
| `dashboard/` | `make_dashboard.py`, `dashboard.html`, `dashboard.png` (four versions on score, tokens, latency, ungrounded citations) |
| `ERRORS.csv` | Step 4: 60 labelled mistakes (E1 to E8), 15 per version |
| `experiments/cap40`, `experiments/cap100` | Step 5 memory-size experiment (kept outside `results/` because the file names match the main run) |
| `analysis/` | Scripts that produced numbers in the report (see below) |
| `report/` | Step 6: `i222391_Report.pdf` and `main.tex` |
| `DEVIATIONS.md` | Everything that differs from the fixed rules, and what was not run |
| `summary_dev.txt` | Output of `python -m harness.summarize --group G31 --split dev` |
| `.github/workflows/regression.yml` | Automatic test on every push (set Actions variables `QA_GROUP=G31`, `QA_MEMORY=M1`) |

Not in the repository: `secret_test_questions.jsonl`, the adapter weights and `data_sft.jsonl` (regenerate it with `python -m harness.build_sft_data --out data_sft.jsonl`).

## How M1 works (short)

After every turn the base model (adapter off) rewrites a bullet summary of what the **user** said; a question-only message skips the rewrite; corrections replace old facts. A one-to-four-word search line (for example "theft") is used only as the retrieval hint. The ids the assistant cited are kept separately. Full rules and examples: `MEMORY.md`.

## Reproduce

```bash
python -m venv .venv && .venv\Scripts\activate          # Windows
pip install -r requirements.txt
pip install "transformers>=4.56,<5"                      # required: see DEVIATIONS.md
```

A T4-class GPU is needed for the real runs (the `hf` backend loads the model in 4-bit). The adapter must be at `adapters/a1` (download it from the link above).

```bash
# one dev run (repeat for M0/M1 and A0/A1, and seeds 13, 42, 2026)
python -m harness.evaluate --group G31 --memory M1 --adapter A1 --adapter-path adapters/a1 --split dev --seed 13
python -m harness.summarize --group G31 --split dev

# secret test (needs secret_test_questions.jsonl from the instructor)
python -m harness.evaluate --group G31 --memory M1 --adapter A1 --adapter-path adapters/a1 \
       --split test --questions secret_test_questions.jsonl --seed 13
python -m harness.trace_export --group G31 --split test

# memory-size experiment (cap in tokens; copy the outputs out of results/ afterwards)
QA_M1_MAX_TOKENS=40 python -m harness.evaluate --group G31 --memory M1 --adapter A1 --adapter-path adapters/a1 --split dev --seed 13
```

Pipeline check without a GPU: `python -m harness.evaluate --group G31 --memory M1 --adapter A0 --split smoke --backend mock` (mock results are never submitted).

## Analysis scripts

| Script | What it does |
| --- | --- |
| `analysis/hash_check.py` | Prints the config, prompt, corpus and adapter hashes of every dev run (change `_dev_` to `_test_` for the test runs) |
| `analysis/cost_table.py` | Tokens, latency and summary statistics per version from the dev traces |
| `analysis/test_types.py` | Abstain and "cites unseen" rates by question type for the secret-test runs |
| `analysis/cap_diagnostic.py`, `analysis/cap_experiment.py` | Summary-size diagnostic and the cap 40/100/200 comparison |
| `analysis/keyword_check.py` | Finds gold keywords that sit inside a year (the scoring-rule caveat in the report) |
| `analysis/trace_viewer.py` | Shows one turn's memory read, retrieval, answer and gold: `python analysis/trace_viewer.py M1+A1 13 DEV-T4-0079 5` |
| `analysis/errors_sampler.py` | Drafted the first guess of the error codes before manual labelling |

## Known limitations

- Only 5 of 12 secret-test runs and one seed for the memory-size experiment (GPU quota).
- The practice-set "correct" rule is a keyword substring match; one gold turn was credited by accident (equally for all versions).
- One adapter (one training seed); at temperature 0.2 the seeds are nearly deterministic, so intervals reflect sampling of conversations.
- M1's retrieval hint never carries a section number, which hurts amendment questions; the trained model can then invent a plausible but wrong amendment note that also passes the citation check.
- The harness token counts omit M1's summary call (estimated at about 500 extra tokens per turn).