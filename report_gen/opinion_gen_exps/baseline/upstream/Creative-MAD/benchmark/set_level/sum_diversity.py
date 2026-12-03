import json
import os

# --- Configuration (Matching your bash scripts) ---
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

METRICS = [
    "vendi_score"  # Semantic Diversity Score (Vendi Score)
]
GROUP_METRICS = [
    "vendi_score_group_mean",
    "vendi_score_group_std",
]

def main():
    print("="*80)
    print("Aggregate Set-Level Metrics (Semantic Diversity / Vendi Score)")
    print("="*80)

    # To store all results for CSV export
    all_results = []

    for dataset in DATASETS:
        print(f"\nDataset: {dataset}")
        print("-" * 65)
        # Table Header (dynamic, will be printed after detecting mode from first file)
        header_printed = False

        for method in METHOD_NAMES:
            # Construct exact file path
            file_path = os.path.join(
                BASE_RESULTS_DIR, 
                dataset, 
                MODEL_NAME, 
                "evaluation", 
                "instance_level", 
                f"{method}_infer_diversity.jsonl"
            )

            file_exists = os.path.exists(file_path)
            # Tracking sums and counts for both modes
            sums = {m: 0.0 for m in METRICS}
            counts = {m: 0 for m in METRICS}
            group_sums = {m: 0.0 for m in GROUP_METRICS}
            group_counts = {m: 0 for m in GROUP_METRICS}
            valid_data_found = False
            is_group_mode = False

            if file_exists:
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                            # Detect mode from first valid line
                            if not valid_data_found:
                                is_group_mode = "vendi_score_group_mean" in data
                            # Extract metrics
                            if is_group_mode:
                                for m in GROUP_METRICS:
                                    val = data.get(m)
                                    if val is not None:
                                        group_sums[m] += float(val)
                                        group_counts[m] += 1
                                        valid_data_found = True
                            else:
                                for m in METRICS:
                                    val = data.get(m)
                                    if val is not None:
                                        sums[m] += float(val)
                                        counts[m] += 1
                                        valid_data_found = True
                        except json.JSONDecodeError:
                            continue

            # Print header once per dataset (after we know the mode)
            if not header_printed:
                if is_group_mode:
                    header = f"| {'Method':<20} | {'Vendi Mean':<14} | {'Vendi Std':<14} |"
                    print(header)
                    print("|" + "-"*22 + "|" + "-"*16 + "|" + "-"*16 + "|")
                else:
                    header = f"| {'Method':<20} | {'Semantic Diversity (Vendi Score)':<38} |"
                    print(header)
                    print("|" + "-"*22 + "|" + "-"*40 + "|")
                header_printed = True

            # Calculate averages if valid data found
            if valid_data_found:
                if is_group_mode:
                    mean_val = (group_sums["vendi_score_group_mean"] / group_counts["vendi_score_group_mean"]) if group_counts["vendi_score_group_mean"] > 0 else 0.0
                    std_val = (group_sums["vendi_score_group_std"] / group_counts["vendi_score_group_std"]) if group_counts["vendi_score_group_std"] > 0 else 0.0
                    row_data = {
                        "Dataset": dataset,
                        "Method": method,
                        "vendi_score_group_mean": mean_val,
                        "vendi_score_group_std": std_val,
                    }
                    all_results.append(row_data)
                    row_str = f"| {method:<20} | {mean_val:<14.4f} | {std_val:<14.4f} |"
                    print(row_str)
                else:
                    averages = {}
                    for m in METRICS:
                        averages[m] = (sums[m] / counts[m]) if counts[m] > 0 else 0.0
                    row_data = {
                        "Dataset": dataset,
                        "Method": method,
                        **averages
                    }
                    all_results.append(row_data)
                    row_str = f"| {method:<20} | {averages['vendi_score']:<38.4f} |"
                    print(row_str)
            else:
                # File missing or no valid data, write N/A
                row_data = {
                    "Dataset": dataset,
                    "Method": method,
                    "vendi_score": "N/A",
                    "vendi_score_group_mean": "N/A",
                    "vendi_score_group_std": "N/A",
                }
                all_results.append(row_data)
                reason = "File not found" if not file_exists else "No valid data"
                row_str = f"| {method:<20} | {'N/A (' + reason + ')':<38} |"
                print(row_str)

    # --- Export to CSV ---
    csv_path = "set_level_diversity_summary.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        # Write CSV header
        headers = ["Dataset", "Method", "vendi_score", "vendi_score_group_mean", "vendi_score_group_std"]
        f.write(",".join(headers) + "\n")
        # Write rows
        for res in all_results:
            def fmt(val):
                return f"{val:.4f}" if isinstance(val, float) else str(val)
            row = [
                res["Dataset"],
                res["Method"],
                fmt(res.get("vendi_score", "N/A")),
                fmt(res.get("vendi_score_group_mean", "N/A")),
                fmt(res.get("vendi_score_group_std", "N/A")),
            ]
            f.write(",".join(row) + "\n")
    print("\n" + "="*80)
    print(f"Summary successfully saved to '{csv_path}'")
    print("="*80)

if __name__ == "__main__":
    main()
