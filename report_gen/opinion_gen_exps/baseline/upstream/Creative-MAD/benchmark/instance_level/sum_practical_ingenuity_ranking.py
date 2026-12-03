"""
Summary: Practical Ingenuity Ranking (Pairwise LLM-as-a-Judge)

Reads practical_ingenuity_ranking_summary.json from each dataset's evaluation
directory and prints:
  1. Per-dataset table: win_rate + avg_rank_position + rank for each method
  2. Cross-dataset aggregate table: avg win_rate, avg rank position, overall rank
  3. Pairwise head-to-head win-rate matrix (across all datasets)

Metric interpretation:
  win_rate         – fraction of pairwise comparisons won (higher = better)
  avg_rank_pos     – average rank position per sample (lower = better, 0 = #1)
  final_rank       – overall placement across datasets (lower = better)

Usage:
    python sum_practical_ingenuity_ranking.py
"""

import json
import os
from collections import defaultdict

# --- Configuration ---
TARGET_JUDGE_POSTFIX = "Qwen/Qwen3.5-397B-A17B"

BASE_RESULTS_DIR = "results"
METHOD_NAMES = [
    "cw_regenerate", 
    "cw_self_refine", 
    "cw_som", 
    "cw_mad", 
    "cw_mad_heto_persona",
    "cw_mad_cognitive",
]
DATASETS = ["LiveIdea", "ArgumentAnnotatedEssays", "MacGyver", "ArenaHard"]
MODEL_NAME = "Qwen3-8B"

RANK_MEDAL = {1: "🥇", 2: "🥈", 3: "🥉"}


def get_summary_path(dataset: str) -> str:
    suffix = f"_{TARGET_JUDGE_POSTFIX.replace('/', '_')}" if TARGET_JUDGE_POSTFIX else ""
    return os.path.join(
        BASE_RESULTS_DIR, dataset, MODEL_NAME,
        "evaluation", "instance_level",
        f"practical_ingenuity_ranking_summary{suffix}.json"
    )


def load_summary(dataset: str) -> dict | None:
    path = get_summary_path(dataset)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rank_methods(method_scores: dict, higher_is_better: bool = True) -> dict[str, int]:
    """Returns {method: rank (1-based)} sorted by score."""
    sorted_methods = sorted(
        method_scores.items(),
        key=lambda x: x[1],
        reverse=higher_is_better
    )
    return {method: i + 1 for i, (method, _) in enumerate(sorted_methods)}


def print_separator(width: int = 78):
    print("-" * width)


def main():
    W = 82
    print("=" * W)
    print("Aggregate Metric: Practical Ingenuity Ranking  [win_rate: higher = better]")
    print("=" * W)

    # -----------------------------------------------------------------------
    # Per-dataset tables
    # -----------------------------------------------------------------------
    all_results = []  # list of dicts for CSV export
    # For cross-dataset aggregation: method -> list of (win_rate, avg_rank_pos)
    cross_win_rates  = defaultdict(list)
    cross_rank_pos   = defaultdict(list)
    # For pairwise matrix: (method_a, method_b) -> list of win-rates for A
    pairwise_cross   = defaultdict(list)  # key: "A_vs_B", val: list of A's win-rates

    for dataset in DATASETS:
        summary = load_summary(dataset)

        print(f"\nDataset: {dataset}")
        print_separator(W)

        if summary is None:
            print(f"  ⚠️  No ranking summary found at: {get_summary_path(dataset)}")
            continue

        rank_pos   = summary.get("avg_rank_position_per_sample", {})
        n_samples  = summary.get("n_samples", "?")
        n_gens     = summary.get("n_generations_available", "?")
        select_gen = summary.get("select_gen", "?")
        
        pairwise_stats = summary.get("pairwise_stats", {})
        if not pairwise_stats:
            print(f"  ⚠️  No 'pairwise_stats' found in summary. Please re-run ranker.sh first to generate cache and pairwise stats.")
            continue

        # -------------------------------------------------------------------
        # DYNAMIC RECALCULATION: Isolated Sub-graph Win Rate
        # We only count wins/matches against opponents present in METHOD_NAMES.
        # -------------------------------------------------------------------
        agg_wins = defaultdict(int)
        agg_match = defaultdict(int)
        
        for m1 in METHOD_NAMES:
            if m1 not in pairwise_stats:
                continue
            for m2 in METHOD_NAMES:
                if m1 == m2:
                    continue
                stats = pairwise_stats[m1].get(m2)
                if stats:
                    agg_wins[m1] += stats.get("wins", 0)
                    agg_match[m1] += stats.get("matches", 0)
                    
        win_rates = {}
        for m in METHOD_NAMES:
            if agg_match[m] > 0:
                win_rates[m] = agg_wins[m] / agg_match[m]
            elif m in pairwise_stats:
                win_rates[m] = 0.0
                
        # Derive a local final rank based on this dynamic win rate
        active_in_json = [m for m in METHOD_NAMES if m in win_rates]
        final_rank = sorted(active_in_json, key=lambda m: (-win_rates[m], rank_pos.get(m, float('inf'))))

        print(f"  Samples: {n_samples} | Generations: {n_gens} | Select-gen: {select_gen}")
        print(f"  Model: {summary.get('model', '?')}")
        print(f"  (Note: Win Rate dynamically recalculated exclusively for the {len(METHOD_NAMES)} selected methods)")
        print()

        # Rank by win_rate
        rank_by_wr = rank_methods(win_rates, higher_is_better=True)

        # Table header
        col_m   = 22
        col_wr  = 12
        col_r   = 8
        col_cmp = 18
        header = (
            f"| {'Method':<{col_m}} "
            f"| {'Win Rate':>{col_wr}} "
            f"| {'Rank':>{col_r}} "
            f"| {'W / L+T':>{col_cmp}} |"
        )
        print(header)
        sep = (
            "|" + "-" * (col_m + 2) +
            "|" + "-" * (col_wr + 2) +
            "|" + "-" * (col_r + 2) +
            "|" + "-" * (col_cmp + 2) + "|"
        )
        print(sep)

        for method in METHOD_NAMES:
            wr   = win_rates.get(method)
            rank = rank_by_wr.get(method, "-")
            wins = agg_wins.get(method, 0)
            matches = agg_match.get(method, 0)
            losses_ties = matches - wins

            if wr is None:
                print(f"| {method:<{col_m}} | {'N/A':>{col_wr}} | {'':>{col_r}} | {'':>{col_cmp}} |")
                continue

            medal = RANK_MEDAL.get(rank, "  ")
            rank_str = f"{medal} #{rank}"
            wl_str = f"{wins} W / {losses_ties} L+T"

            row = (
                f"| {method:<{col_m}} "
                f"| {wr:>{col_wr}.4f} "
                f"| {rank_str:>{col_r + 3}} "
                f"| {wl_str:>{col_cmp}} |"
            )
            print(row)

            # Collect for cross-dataset
            cross_win_rates[method].append(wr)

            # Collect for CSV
            all_results.append({
                "Dataset": dataset,
                "Method":  method,
                "Win_Rate":     round(wr, 6),
                "Rank_in_Dataset": rank,
                "Wins":    wins,
                "Matches": matches,
            })

        # print final ranking string
        rank_str_list = " > ".join(
            f"{RANK_MEDAL.get(i+1, '')}#{i+1} {m}"
            for i, m in enumerate(final_rank)
            if m in win_rates
        )
        print(f"\n  Final ranking: {rank_str_list}")

    # -----------------------------------------------------------------------
    # Cross-dataset aggregate table
    # -----------------------------------------------------------------------
    print("\n" + "=" * W)
    print("Overall Win Rate (averaged across all datasets)  [higher = better]")
    print("=" * W)

    overall_scores = {}
    for method in METHOD_NAMES:
        wrs = cross_win_rates[method]
        if wrs:
            overall_scores[method] = {
                "avg_wr":  sum(wrs) / len(wrs),
                "n_ds":    len(wrs),
            }

    # Sort by avg_wr desc
    ranked_overall = sorted(
        overall_scores.items(),
        key=lambda x: -x[1]["avg_wr"]
    )

    col_m2 = 22
    col_wr2 = 14
    col_r2  = 8
    col_nd  = 10
    header2 = (
        f"| {'Method':<{col_m2}} "
        f"| {'Avg Win Rate':>{col_wr2}} "
        f"| {'Overall Rank':>{col_r2 + 3}} "
        f"| {'#Datasets':>{col_nd}} |"
    )
    print(header2)
    sep2 = (
        "|" + "-" * (col_m2 + 2) +
        "|" + "-" * (col_wr2 + 2) +
        "|" + "-" * (col_r2 + 5) +
        "|" + "-" * (col_nd + 2) + "|"
    )
    print(sep2)

    for i, (method, stats) in enumerate(ranked_overall):
        rank = i + 1
        medal = RANK_MEDAL.get(rank, "  ")
        rank_str = f"{medal} #{rank}"
        row = (
            f"| {method:<{col_m2}} "
            f"| {stats['avg_wr']:>{col_wr2}.4f} "
            f"| {rank_str:>{col_r2 + 6}} "
            f"| {stats['n_ds']:>{col_nd}} |"
        )
        print(row)

    # -----------------------------------------------------------------------
    # Per-dataset rank summary (compact view)
    # -----------------------------------------------------------------------
    print("\n" + "=" * W)
    print("Rank Position per Dataset  (1 = best)")
    print("=" * W)

    # Header row with dataset names
    ds_col = 10
    header_ds = f"| {'Method':<{col_m2}} |"
    for ds in DATASETS:
        header_ds += f" {ds[:ds_col]:<{ds_col}} |"
    header_ds += f" {'Overall':<9} |"
    print(header_ds)

    sep_ds = "|" + "-" * (col_m2 + 2) + "|"
    for _ in DATASETS:
        sep_ds += "-" * (ds_col + 2) + "|"
    sep_ds += "-" * 11 + "|"
    print(sep_ds)

    for method in METHOD_NAMES:
        row_ds = f"| {method:<{col_m2}} |"
        ranks_seen = []
        for ds in DATASETS:
            # Find rank from all_results
            entry = next(
                (r for r in all_results if r["Dataset"] == ds and r["Method"] == method),
                None
            )
            if entry:
                r = entry["Rank_in_Dataset"]
                ranks_seen.append(r)
                medal = RANK_MEDAL.get(r, "  ")
                cell = f"{medal}#{r}"
            else:
                cell = "N/A"
            row_ds += f" {cell:<{ds_col}} |"
        # Overall rank
        overall_rank = next(
            (i + 1 for i, (m, _) in enumerate(ranked_overall) if m == method),
            None
        )
        if overall_rank:
            medal = RANK_MEDAL.get(overall_rank, "  ")
            overall_cell = f"{medal}#{overall_rank}"
        else:
            overall_cell = "N/A"
        row_ds += f" {overall_cell:<9} |"
        print(row_ds)

    # -----------------------------------------------------------------------
    # Export CSV
    # -----------------------------------------------------------------------
    csv_path = "practical_ingenuity_ranking_summary.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        headers = ["Dataset", "Method", "win_rate",
                   "rank_in_dataset", "wins", "matches"]
        f.write(",".join(headers) + "\n")
        for res in all_results:
            row = [
                res["Dataset"],
                res["Method"],
                f"{res['Win_Rate']:.6f}",
                str(res["Rank_in_Dataset"]),
                str(res["Wins"]),
                str(res["Matches"]),
            ]
            f.write(",".join(row) + "\n")

    print("\n" + "=" * W)
    print(f"Summary saved to '{csv_path}'")
    print("Metric: win_rate ↑ better")
    print("=" * W)


if __name__ == "__main__":
    main()
