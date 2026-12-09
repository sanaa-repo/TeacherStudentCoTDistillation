#!/usr/bin/env python3
"""Filter GSM8K teacher CoT traces: correctness, quality, diversity selection.

CPU-only. Loads openai/gsm8k train gold joined by question_id = train index.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

STORE = Path("/cursor/stores/bc-6a59f761-778f-4af2-a86b-9ac26b4ff773")
DEFAULT_TRACES = STORE / "docs/data/teacher_traces.jsonl"
DEFAULT_OUT_DIR = STORE / "docs/data"
DEFAULT_RESULTS_MD = STORE / "docs/filtering-results.md"

FINAL_ANSWER_RE = re.compile(
    r"(?i)final\s*answer\s*[:\-]\s*([-+]?\d[\d,]*(?:\.\d+)?)"
)
HASH_ANSWER_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
STEP_RE = re.compile(r"(?i)\bstep\s*\d+\b|^\s*\d+[\.\)]\s+", re.M)
ARITH_LINE_RE = re.compile(r".*[=+\-*/].*\d")


def normalize_number(raw: str) -> Optional[float]:
    s = raw.strip().replace(",", "").replace("$", "").replace("%", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def extract_gold(answer_field: str) -> Optional[float]:
    if "####" in answer_field:
        tail = answer_field.split("####")[-1]
        m = NUMBER_RE.search(tail)
        if m:
            return normalize_number(m.group(0))
    nums = NUMBER_RE.findall(answer_field)
    if nums:
        return normalize_number(nums[-1])
    return None


def extract_pred(trace: str) -> tuple[Optional[float], str]:
    """Return (value, method) where method is final_answer|hash|last_number|none."""
    m = FINAL_ANSWER_RE.search(trace)
    if m:
        v = normalize_number(m.group(1))
        if v is not None:
            return v, "final_answer"
    m = HASH_ANSWER_RE.search(trace)
    if m:
        v = normalize_number(m.group(1))
        if v is not None:
            return v, "hash"
    nums = NUMBER_RE.findall(trace)
    if nums:
        v = normalize_number(nums[-1])
        if v is not None:
            return v, "last_number"
    return None, "none"


def answers_match(pred: float, gold: float) -> bool:
    if math.isfinite(pred) and math.isfinite(gold):
        if abs(pred - gold) < 1e-6:
            return True
        # integer-ish equality after rounding common float noise
        if abs(pred - round(pred)) < 1e-9 and abs(gold - round(gold)) < 1e-9:
            return int(round(pred)) == int(round(gold))
    return False


def has_steps(trace: str) -> bool:
    if STEP_RE.search(trace):
        return True
    lines = [ln.strip() for ln in trace.splitlines() if ln.strip()]
    arith = sum(1 for ln in lines if ARITH_LINE_RE.search(ln))
    return arith >= 2 and len(lines) >= 2


def quality_flags(row: dict[str, Any]) -> dict[str, Any]:
    trace = row["trace"]
    char_len = len(trace)
    tokens = row.get("generated_tokens")
    length_ok = 40 <= char_len <= 2500
    if tokens is not None:
        length_ok = length_ok and 30 <= int(tokens) <= 800
    steps_ok = has_steps(trace)
    finish = row.get("finish_reason") or ""
    finish_ok = finish == "stop"
    passes = length_ok and steps_ok
    # soft score: higher is better
    # prefer mid length ~400–900 chars
    mid = abs(math.log1p(char_len) - math.log1p(600.0))
    score = 0.0
    if passes:
        score += 10.0
    if steps_ok:
        score += 3.0
    if finish_ok:
        score += 1.0
    score -= mid  # closer to mid-band → less penalty
    if tokens is not None and 50 <= int(tokens) <= 400:
        score += 0.5
    return {
        "char_len": char_len,
        "length_ok": length_ok,
        "steps_ok": steps_ok,
        "finish_ok": finish_ok,
        "quality_pass": passes,
        "quality_score": round(score, 4),
    }


def word_trigrams(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < 3:
        return set(words)
    return {" ".join(words[i : i + 3]) for i in range(len(words) - 2)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def select_one(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick one keep among correct traces for a question."""
    if len(candidates) == 1:
        return candidates[0]

    quality_passers = [c for c in candidates if c["quality_pass"]]
    pool = quality_passers if quality_passers else candidates

    # Prefetch trigrams
    tris = {id(c): word_trigrams(c["trace"]) for c in pool}

    best = None
    best_key = None
    for c in pool:
        others = [o for o in pool if o is not c]
        if others:
            mean_sim = sum(jaccard(tris[id(c)], tris[id(o)]) for o in others) / len(others)
        else:
            mean_sim = 0.0
        # Maximize quality, then minimize similarity (more diverse), then lower trace_id
        key = (c["quality_score"], -mean_sim, -c["trace_id"])
        if best_key is None or key > best_key:
            best_key = key
            best = c
            best["_diversity_mean_sim"] = round(mean_sim, 4)
    assert best is not None
    return best


def load_traces(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_gsm8k_gold() -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="train")
    golds = []
    for i in range(len(ds)):
        ans = ds[i]["answer"]
        golds.append(
            {
                "question_id": i,
                "question": ds[i]["question"],
                "gold_answer_raw": ans,
                "gold": extract_gold(ans),
            }
        )
    return golds


def verify_join(golds: list[dict[str, Any]], traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Spot-check that question_id aligns with train index via numeric cue overlap."""
    by_qid: dict[int, list[dict]] = defaultdict(list)
    for t in traces:
        by_qid[t["question_id"]].append(t)

    checks = []
    for i in [0, 1, 2, 3, 4, 5, 6]:
        g = golds[i]
        # Pull first number from question (often a key quantity) and see if it appears in traces
        q_nums = set(NUMBER_RE.findall(g["question"]))
        sample = by_qid[i][0]["trace"] if by_qid[i] else ""
        overlap = bool(q_nums & set(NUMBER_RE.findall(sample)))
        checks.append(
            {
                "question_id": i,
                "question_prefix": g["question"][:80],
                "gold": g["gold"],
                "trace_has_question_numbers": overlap,
                "trace_prefix": sample[:80],
            }
        )
    return checks


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, default=DEFAULT_TRACES)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--results-md", type=Path, default=DEFAULT_RESULTS_MD)
    ap.add_argument(
        "--keep-all-correct",
        action="store_true",
        help="If set, filtered_selected.jsonl = all quality-passing correct traces "
        "(still one-per-question is the default without this flag).",
    )
    args = ap.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    traces = load_traces(args.traces)
    golds = load_gsm8k_gold()
    join_checks = verify_join(golds, traces)

    # Fail loudly if join looks broken
    bad = [c for c in join_checks if not c["trace_has_question_numbers"]]
    if bad:
        blocker = {
            "status": "blocked",
            "reason": "GSM8K join ambiguous: question numbers missing from traces",
            "bad_checks": bad,
            "join_checks": join_checks,
        }
        (out_dir / "filter_stats.json").write_text(json.dumps(blocker, indent=2))
        args.results_md.write_text(
            "# Filtering results — BLOCKED\n\n"
            "GSM8K join by `question_id` = train index looks wrong for some spot-checks.\n\n"
            f"```json\n{json.dumps(blocker, indent=2)}\n```\n"
        )
        raise SystemExit("Join verification failed; see filtering-results.md")

    gold_by_id = {g["question_id"]: g for g in golds}
    max_qid = max(t["question_id"] for t in traces)
    if max_qid >= len(golds):
        raise SystemExit(f"question_id {max_qid} exceeds GSM8K train size {len(golds)}")

    labeled: list[dict[str, Any]] = []
    status_counts = {"correct": 0, "incorrect": 0, "unparseable": 0}
    extract_methods: dict[str, int] = defaultdict(int)
    by_qid_correct: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for t in traces:
        g = gold_by_id[t["question_id"]]
        pred, method = extract_pred(t["trace"])
        extract_methods[method] += 1
        qf = quality_flags(t)

        if pred is None or g["gold"] is None:
            status = "unparseable"
        elif answers_match(pred, g["gold"]):
            status = "correct"
        else:
            status = "incorrect"
        status_counts[status] += 1

        row = {
            "question_id": t["question_id"],
            "trace_id": t["trace_id"],
            "trace": t["trace"],
            "model": t.get("model"),
            "finish_reason": t.get("finish_reason"),
            "generated_tokens": t.get("generated_tokens"),
            "pred": pred,
            "gold": g["gold"],
            "extract_method": method,
            "status": status,
            **qf,
        }
        labeled.append(row)
        if status == "correct":
            by_qid_correct[t["question_id"]].append(row)

    correct_rows = [r for r in labeled if r["status"] == "correct"]
    write_jsonl(out_dir / "filtered_correct.jsonl", correct_rows)

    selected: list[dict[str, Any]] = []
    n_questions_with_correct = 0
    n_questions_multi_correct = 0
    n_selected_quality_pass = 0

    for qid in sorted(by_qid_correct.keys()):
        cands = by_qid_correct[qid]
        n_questions_with_correct += 1
        if len(cands) > 1:
            n_questions_multi_correct += 1
        if args.keep_all_correct:
            chosen_list = [c for c in cands if c["quality_pass"]] or cands
            for c in chosen_list:
                out = dict(c)
                out["selection_mode"] = "keep_all_correct"
                selected.append(out)
                if out["quality_pass"]:
                    n_selected_quality_pass += 1
        else:
            pick = select_one(cands)
            out = dict(pick)
            out["selection_mode"] = "pick_one"
            selected.append(out)
            if out["quality_pass"]:
                n_selected_quality_pass += 1

    write_jsonl(out_dir / "filtered_selected.jsonl", selected)

    n_traces = len(traces)
    n_questions = len({t["question_id"] for t in traces})
    quality_pass_correct = sum(1 for r in correct_rows if r["quality_pass"])

    stats = {
        "n_traces": n_traces,
        "n_questions": n_questions,
        "gsm8k_train_size": len(golds),
        "join_verified": True,
        "join_spot_checks": join_checks,
        "status_counts": status_counts,
        "status_rates": {k: round(v / n_traces, 4) for k, v in status_counts.items()},
        "extract_methods": dict(extract_methods),
        "n_correct_traces": status_counts["correct"],
        "n_correct_quality_pass": quality_pass_correct,
        "n_questions_with_ge1_correct": n_questions_with_correct,
        "n_questions_with_0_correct": n_questions - n_questions_with_correct,
        "n_questions_multi_correct": n_questions_multi_correct,
        "selection_mode": "keep_all_correct" if args.keep_all_correct else "pick_one",
        "n_selected": len(selected),
        "n_selected_quality_pass": n_selected_quality_pass,
        "correctness_rate_per_trace": round(status_counts["correct"] / n_traces, 4),
        "question_coverage_ge1_correct": round(n_questions_with_correct / n_questions, 4),
        "outputs": {
            "filter_stats": str(out_dir / "filter_stats.json"),
            "filtered_correct": str(out_dir / "filtered_correct.jsonl"),
            "filtered_selected": str(out_dir / "filtered_selected.jsonl"),
            "filtering_results_md": str(args.results_md),
        },
    }
    (out_dir / "filter_stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    md = f"""# Filtering results (midway)

## Join

`question_id` = `openai/gsm8k` train sequential index. Spot-checked indices 0–6
(Natalia/72, Weng/10, Betty/5, Julie/42, James/624, Mark/35, Albert/48) — **OK**.

## Counts

| Metric | Value |
|--------|------:|
| Traces | {n_traces} |
| Questions | {n_questions} |
| Correct traces | {status_counts['correct']} ({100 * status_counts['correct'] / n_traces:.1f}%) |
| Incorrect traces | {status_counts['incorrect']} ({100 * status_counts['incorrect'] / n_traces:.1f}%) |
| Unparseable traces | {status_counts['unparseable']} ({100 * status_counts['unparseable'] / n_traces:.1f}%) |
| Correct + quality-pass | {quality_pass_correct} |
| Questions with ≥1 correct | {n_questions_with_correct} ({100 * n_questions_with_correct / n_questions:.1f}%) |
| Questions with 0 correct | {n_questions - n_questions_with_correct} |
| Questions with ≥2 correct | {n_questions_multi_correct} |
| Selection mode | `{stats['selection_mode']}` |
| Selected keeps | {len(selected)} |
| Selected that pass quality | {n_selected_quality_pass} |

## Extract methods

```json
{json.dumps(dict(extract_methods), indent=2)}
```

## Outputs

- `{out_dir / 'filter_stats.json'}`
- `{out_dir / 'filtered_correct.jsonl'}` — all correct traces
- `{out_dir / 'filtered_selected.jsonl'}` — one keep per question with ≥1 correct (default)
- Plan: `{STORE / 'docs/filtering-plan.md'}`
- Script: `{STORE / 'docs/data/filter_teacher_traces.py'}`

## Notes

- Default selection is **pick 1** diverse/quality-best correct CoT per question.
- Pass `--keep-all-correct` to emit all quality-passing correct traces instead.
- Heuristics only (length, step structure, trigram Jaccard); no LLM judge; CPU-only.
"""
    args.results_md.write_text(md)
    print(json.dumps({k: stats[k] for k in (
        "n_traces", "status_counts", "n_questions_with_ge1_correct",
        "n_selected", "selection_mode",
    )}, indent=2))


if __name__ == "__main__":
    main()
