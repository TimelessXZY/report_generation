"""
Lexical Diversity Score (Self-ROUGE-L or Distinct-3)


Calculates one of:
    - Self-ROUGE-L: average pairwise ROUGE-L f-measure. Closer to 0 means MORE diverse.
    - Distinct-3:   ratio of unique 3-grams over total 3-grams. Closer to 1 means MORE diverse.
    - Self-BLEU:    average pairwise BLEU (Div-BLEU = 1 - Self-BLEU, higher is better).

Outputs one additional attribute to each JSONL line depending on the chosen method:
    ``self_rouge_l`` or ``distinct_3`` or ``self_bleu``

Usage:
    python lexical_diversity_scorer.py \
        --input  path/to/input.jsonl \
        --output path/to/output.jsonl \
        [--method rouge|distinct] \
        [--workers N]
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# Module-level scorer so each worker process reuses it after fork
scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)


def _process_line(args: tuple) -> tuple[int, str | None]:
    """Worker function: process one JSONL line. Returns (index, result_json_or_None)."""
    idx, line, method, group_size = args
    try:
        instance = json.loads(line)
        responses = instance.get("responses", [])

        def calc_metric(items):
            if method == "rouge":
                return calc_self_rouge_l(items) if len(items) > 1 else 1.0
            if method == "distinct":
                return calc_distinct_n(items, n=3) if len(items) > 1 else 0.0
            if method == "self_bleu":
                return calc_self_bleu(items) if len(items) > 1 else 0.0
            return 0.0

        if group_size is not None and group_size > 0 and len(responses) > 1:
            import numpy as np
            group_scores = []
            for i in range(0, len(responses), group_size):
                group = responses[i:i+group_size]
                if len(group) > 1:
                    score = calc_metric(group)
                else:
                    score = 0.0 if method != "rouge" else 1.0
                group_scores.append(score)
            instance[f"{method}_group_mean"] = float(np.mean(group_scores))
            instance[f"{method}_group_std"] = float(np.std(group_scores))
            instance[f"{method}_group_list"] = [round(s, 4) for s in group_scores]
        else:
            value = calc_metric(responses)
            instance[method if method != "distinct" else "distinct_3"] = round(value, 4)
        return idx, json.dumps(instance, ensure_ascii=False)
    except json.JSONDecodeError:
        return idx, None

def calc_self_bleu(responses: list[str]) -> float:
    """
    Compute average BLEU score for each response against all others as references.
    Returns mean BLEU (so Div-BLEU = 1 - mean).
    """
    if len(responses) <= 1:
        return 0.0
    scores = []
    smoothie = SmoothingFunction().method1
    for i in range(len(responses)):
        refs = [r.split() for j, r in enumerate(responses) if j != i]
        hyp = responses[i].split()
        if refs:
            score = sentence_bleu(refs, hyp, smoothing_function=smoothie)
            scores.append(score)
    return sum(scores) / len(scores) if scores else 0.0

def calc_self_rouge_l(responses: list[str]) -> float:
    if len(responses) <= 1:
        return 1.0
    scores = []
    for i in range(len(responses)):
        for j in range(i + 1, len(responses)):
            score = scorer.score(str(responses[i]), str(responses[j]))['rougeL'].fmeasure
            scores.append(score)
    return sum(scores) / len(scores) if scores else 1.0

def calc_distinct_n(responses: list[str], n: int = 3) -> float:
    unique_ngrams = set()
    total_ngrams = 0
    for resp in responses:
        tokens = str(resp).lower().split()
        for i in range(len(tokens) - n + 1):
            unique_ngrams.add(tuple(tokens[i:i+n]))
            total_ngrams += 1
    return len(unique_ngrams) / total_ngrams if total_ngrams > 0 else 0.0

def process_file(input_path: str, output_path: str, method: str = "rouge", workers: int = None, group_size: int = None) -> None:
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [l.strip() for l in in_path.read_text("utf-8").splitlines() if l.strip()]
    n_workers = workers or os.cpu_count() or 1
    print(f"Calculating Lexical Diversity ({method}) for {len(lines)} instances using {n_workers} workers ...")

    results = [None] * len(lines)
    tasks = [(i, line, method, group_size) for i, line in enumerate(lines)]

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_process_line, task): task[0] for task in tasks}
        done = 0
        for future in as_completed(futures):
            idx, result = future.result()
            results[idx] = result
            done += 1
            if done % 10 == 0 or done == len(lines):
                print(f"  ... {done}/{len(lines)} done", file=sys.stderr)

    with out_path.open("w", encoding="utf-8") as fout:
        for result in results:
            if result is not None:
                fout.write(result + "\n")

    print(f"Done. Results written to '{output_path}'.")

def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Lexical Diversity (Self-ROUGE-L, Distinct-3, or Self-BLEU/Div-BLEU).")
    parser.add_argument("--input", required=True, help="Input JSONL file path.")
    parser.add_argument("--output", required=True, help="Output JSONL file path.")
    parser.add_argument(
        "--method",
        default="self_bleu",
        choices=["rouge", "distinct", "self_bleu"],
        help="Scoring method: 'rouge' (Self-ROUGE-L), 'distinct' (Distinct-3), or 'self_bleu' (Div-BLEU = 1 - Self-BLEU). Default: self_bleu."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=f"Number of parallel worker processes (default: all CPU cores = {os.cpu_count()})."
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=None,
        help="If set, split responses into groups of this size, compute metric for each group, then report mean and std. Default: None (no grouping, original behavior)."
    )
    args = parser.parse_args()

    process_file(args.input, args.output, method=args.method, workers=args.workers, group_size=args.group_size)

if __name__ == "__main__":
    main()
0