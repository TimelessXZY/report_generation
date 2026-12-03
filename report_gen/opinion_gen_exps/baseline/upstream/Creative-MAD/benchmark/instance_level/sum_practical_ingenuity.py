import json
import os
import statistics


def normalize_score(score):
    return (float(score) - 1.0) / 9.0 * 100.0


def mean(values):
    return sum(values) / len(values) if values else 0.0


def summarize_run_scores(score_matrix):
    """Aggregate scores by independent run, then summarize across runs."""
    if not score_matrix:
        return 0.0, 0.0, 0

    run_count = max(len(row) for row in score_matrix)
    run_means = []

    for run_idx in range(run_count):
        run_scores = [row[run_idx] for row in score_matrix if run_idx < len(row) and row[run_idx] is not None]
        if run_scores:
            run_means.append(mean(run_scores))

    if len(run_means) > 1:
        return mean(run_means), statistics.stdev(run_means), len(run_means)
    if len(run_means) == 1:
        return run_means[0], 0.0, 1
    return 0.0, 0.0, 0

# --- Configuration ---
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
LLMaaJ_NAME = "Qwen/Qwen3.5-397B-A17B"

def main():
    print("="*76)
    print("Aggregate Metric: Normalized Multi-dimensional Creativity Index (0-100)")
    print("="*76)

    # To store all results for CSV export
    all_results = []

    for dataset in DATASETS:
        print(f"\nDataset: {dataset}")
        print("-" * 65)
        
        # Table Header
        header = f"| {'Method':<30} | {'Normalized Score [0-100] (mean ± std)':<40} |"
        print(header)
        print("|" + "-"*32 + "|" + "-"*42 + "|")

        for method in METHOD_NAMES:
            if LLMaaJ_NAME:
                file_path = os.path.join(
                    BASE_RESULTS_DIR, 
                    dataset, 
                    MODEL_NAME, 
                    "evaluation", 
                    "instance_level", 
                    f"{method}_infer_practical_ingenuity_{LLMaaJ_NAME.replace('/', '_')}.jsonl"
                )
            else:
                file_path = os.path.join(
                    BASE_RESULTS_DIR, 
                    dataset, 
                    MODEL_NAME, 
                    "evaluation", 
                    "instance_level", 
                    f"{method}_infer_practical_ingenuity.jsonl"
                )
            if not os.path.exists(file_path):
                print(f"| {method:<30} | {'N/A (File not found)':<27} |")
                # Append N/A row to results
                row_data = {
                    "Dataset": dataset,
                    "Method": method,
                    "Normalized_Score_Display": "N/A",
                    "Avg_Normalized_Score": "N/A",
                    "Std_Normalized_Score": "N/A",
                    "Num_Runs": "N/A",
                }
                all_results.append(row_data)
                continue

            # Track per-instance score lists so we can summarize across runs.
            score_matrix = []

            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        scores_list = data.get("practical_ingenuity_scores", [])
                        normalized_scores = [normalize_score(score) for score in scores_list if score is not None]
                        if normalized_scores:
                            score_matrix.append(normalized_scores)
                    except json.JSONDecodeError:
                        continue

            # Calculate mean and std across independent runs.
            avg_score, std_score, num_runs = summarize_run_scores(score_matrix)
            score_display = f"{avg_score:.4f} ± {std_score:.4f}"

            # Append to overall results for CSV
            row_data = {
                "Dataset": dataset,
                "Method": method,
                "Normalized_Score_Display": score_display,
                "Avg_Normalized_Score": avg_score,
                "Std_Normalized_Score": std_score,
                "Num_Runs": num_runs,
            }
            all_results.append(row_data)

            # Print row for markdown table
            row_str = f"| {method:<30} | {score_display:<40} |"
            print(row_str)

    # --- Export to CSV ---
    csv_path = "normalized_creativity_summary.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        # Write CSV header
        headers = [
            "Dataset",
            "Method",
            "normalized_score_mean_std",
            "avg_normalized_score",
            "std_normalized_score",
            "num_runs_used",
        ]
        f.write(",".join(headers) + "\n")

        # Write rows
        for res in all_results:
            # Handle N/A rows
            if res["Normalized_Score_Display"] == "N/A":
                row = [
                    res["Dataset"],
                    res["Method"],
                    "N/A",
                    "N/A",
                    "N/A",
                    "N/A",
                ]
            else:
                row = [
                    res["Dataset"], 
                    res["Method"], 
                    res["Normalized_Score_Display"],
                    f"{res['Avg_Normalized_Score']:.6f}",
                    f"{res['Std_Normalized_Score']:.6f}",
                    str(res["Num_Runs"]),
                ]
            f.write(",".join(row) + "\n")
            
    print("\n" + "="*60)
    print(f"Summary successfully saved to '{csv_path}'")
    print("="*60)

if __name__ == "__main__":
    main()