# TeacherStudentCoTDistillation

GSM8K teacher→student CoT distillation experiments. Folders are named by what they contain (not by person).

| Folder | Contents |
|--------|----------|
| [`distillation_conditions/`](distillation_conditions/) | Training / evaluation notebooks (teacher gen, unfiltered CoT, correctness-filtered, random-correct, answer-only) |
| [`token_matched_unfiltered_results/`](token_matched_unfiltered_results/) | Token-matched unfiltered CoT baseline run (adapter, preds, eval) |
| [`filter_diversity_length_ablation/`](filter_diversity_length_ablation/) | Filter script, selected traces, Qwen length-ablation notebook, figures, eval JSONs |
| [`chen_l1_l5_lora/`](chen_l1_l5_lora/) | Chen et al. Level 1 vs Level 5 LoRA notebook (separate Gemma track) |

This is the only README in the repo by design — notebooks and code under the experiment folders only.

---

## `distillation_conditions/`

Runnable notebooks only:

- `teacher_generation.ipynb`
- `unfiltered_cot.ipynb` / `unfiltered_cot_evaluation.ipynb`
- `correctness_filtered_cot.ipynb`
- `random_correct_trace.ipynb`
- `answer_only.ipynb`

---

## `token_matched_unfiltered_results/`

Token-matched unfiltered CoT student run (`Qwen/Qwen2.5-1.5B-Instruct`):

- `baseline_results.csv` — summary row (EM **63.68%**, 840/1319, avg gen tokens ≈139.8)
- `token_match_manifest.json`
- `token_matched_unfiltered_cot/` — adapter, checkpoint, `predictions.jsonl`, `evaluation.json`, `training_stats.json`

---

## `filter_diversity_length_ablation/`

Teacher-trace filtering (RQ2) plus CoT length ablation on selected traces (RQ3). Shared selected data lives here.

### Layout

```
filter_diversity_length_ablation/
  filter_teacher_traces.py          # correctness → quality → diversity pick-one
  sanaa_selected_cot_qlora.ipynb    # Qwen2.5-1.5B QLoRA length ablation (100/50/25%)
  data/
    filtered_selected.jsonl         # 7 225 training keeps
    filter_stats.json               # aggregate filter counts
  figures/
    poster_filtering_funnel.png
    poster_length_acc.png
    length_graphs.png
  results/
    eval_selected_{100,50,25}.json
    planned_results_selected.json
```

### Filter pipeline (`filter_teacher_traces.py`)

1. **Correctness** — extract answer vs GSM8K gold (`####`).
2. **Quality** — length band + step/arithmetic heuristics (no LLM judge).
3. **Diversity** — among correct(+quality) traces per question, keep lowest mean word-trigram Jaccard to siblings (`pick_one`).

From `data/filter_stats.json`:

| Stage | Count |
|-------|------:|
| Raw teacher traces | 22 419 |
| Correct | 21 029 |
| Selected (one per covered question) | 7 225 |

**Not checked in here:** raw `teacher_traces.jsonl` (~11 MB) and `filtered_correct.jsonl` (~14 MB). Re-run the filter against the raw pool, or pull those JSONLs from the project agent-store package under `docs/github-upload/01_filter_diversity/data/` / `docs/data/` if you need them locally.

### Length ablation (`sanaa_selected_cot_qlora.ipynb`)

Student: `Qwen/Qwen2.5-1.5B-Instruct` · QLoRA · data = `data/filtered_selected.jsonl`. Truncate CoT to 100% / 50% / 25% length; always keep the `Final answer:` line.

GSM8K EM from `results/eval_selected_*.json` / `planned_results_selected.json`:

| Keep | Acc | Train tokens (approx) | Avg gen tokens |
|------|----:|----------------------:|---------------:|
| 100% | 64.52% | 954 397 | 142.8 |
| 50% | 13.8% | 418 745 | 47.03 |
| 25% | 8.26% | 202 607 | 26.59 |

`planned_results_selected.json` also records an unfiltered CoT midway baseline at **67.25%** (separate from the token-matched run in `token_matched_unfiltered_results/`).

---

## `chen_l1_l5_lora/`

Gemma · GSM8K · GPT-4o CoT · **Level 1 vs Level 5** via LoRA on T4 — approximation, **not** faithful Chen Table 1 full fine-tune. Notebook: `chen_l1_l5_lora.ipynb`.

| Setting | Level 1 | Level 5 |
|---------|--------:|--------:|
| Chen et al. (2025) | 49.66% | 53.42% |
| Our LoRA replication | 24.30% | 25.12% |
