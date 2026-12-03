import json
import os

# --- Configuration ---
BASE_RESULTS_DIR = "results"
METHOD_NAMES = [
    "cw_regenerate", "cw_self_refine", 
    "cw_som", "cw_mad", "cw_mad_heto_persona",
    "cw_mad_cognitive"
]
DATASETS = ["LiveIdea", "ArgumentAnnotatedEssays", "MacGyver", "ArenaHard"]
MODEL_NAME = "Qwen3-8B"


# Add self_bleu as an option
METRICS = [
    "self_bleu",  # or "self_rouge_l", or "self_bleu"
]

METRIC_LABELS = {
    "self_rouge_l": "Self-ROUGE-L Div (Higher is Better)",
    "distinct_3": "Distinct-3 (Higher is Better)",
    "self_bleu": "Div-BLEU (1 - Self-BLEU, Higher is Better)",
}

def main():

    if len(METRICS) != 1:
        raise ValueError("Please provide exactly one metric in METRICS.")

    selected_metric = METRICS[0]
    metric_label = METRIC_LABELS.get(selected_metric, selected_metric)
    if selected_metric == "self_rouge_l":
        group_prefix = "rouge"
    elif selected_metric == "distinct_3":
        group_prefix = "distinct"
    else:
        group_prefix = "self_bleu"
    group_mean_key = f"{group_prefix}_group_mean"
    group_std_key = f"{group_prefix}_group_std"

    print("="*90)
    print(f"Aggregate Set-Level Metrics (Lexical Diversity: {selected_metric})")
    print("="*90)

    all_results = []

    for dataset in DATASETS:
        print(f"\nDataset: {dataset}")
        print("-" * 85)
        header_printed = False

        for method in METHOD_NAMES:
            file_path = os.path.join(
                BASE_RESULTS_DIR, 
                dataset, 
                MODEL_NAME, 
                "evaluation", 
                "instance_level", 
                f"{method}_infer_lexical_diversity.jsonl"
            )

            if not os.path.exists(file_path):
                if not header_printed:
                    header = f"| {'Method':<20} | {metric_label:<55} |"
                    print(header)
                    print("|" + "-"*22 + "|" + "-"*57 + "|")
                    header_printed = True
                print(f"| {method:<20} | {'N/A':<55} |")
                all_results.append(
                    {
                        "Dataset": dataset,
                        "Method": method,
                        selected_metric: "N/A",
                        f"{selected_metric}_group_mean": "N/A",
                        f"{selected_metric}_group_std": "N/A",
                    }
                )
                continue

            sums = {m: 0.0 for m in METRICS}
            counts = {m: 0 for m in METRICS}
            group_sums = {"mean": 0.0, "std": 0.0}
            group_counts = {"mean": 0, "std": 0}
            is_group_mode = False
            valid_data_found = False


            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        if not valid_data_found:
                            is_group_mode = group_mean_key in data
                        if is_group_mode:
                            mean_val = data.get(group_mean_key)
                            std_val = data.get(group_std_key)
                            if mean_val is not None:
                                if selected_metric in ["self_rouge_l", "self_bleu"]:
                                    mean_val = 1.0 - float(mean_val)
                                else:
                                    mean_val = float(mean_val)
                                group_sums["mean"] += mean_val
                                group_counts["mean"] += 1
                                valid_data_found = True
                            if std_val is not None:
                                group_sums["std"] += float(std_val)
                                group_counts["std"] += 1
                                valid_data_found = True
                        else:
                            val = data.get(selected_metric)
                            if val is not None:
                                if selected_metric in ["self_rouge_l", "self_bleu"]:
                                    processed_val = 1.0 - float(val)
                                else:
                                    processed_val = float(val)
                                sums[selected_metric] += processed_val
                                counts[selected_metric] += 1
                                valid_data_found = True
                    except json.JSONDecodeError:
                        continue

            if not header_printed:
                if is_group_mode:
                    header = f"| {'Method':<20} | {metric_label:<35} | {'Std':<15} |"
                    print(header)
                    print("|" + "-"*22 + "|" + "-"*37 + "|" + "-"*17 + "|")
                else:
                    header = f"| {'Method':<20} | {metric_label:<55} |"
                    print(header)
                    print("|" + "-"*22 + "|" + "-"*57 + "|")
                header_printed = True

            if is_group_mode and valid_data_found:
                mean_val = (group_sums["mean"] / group_counts["mean"]) if group_counts["mean"] > 0 else 0.0
                std_val = (group_sums["std"] / group_counts["std"]) if group_counts["std"] > 0 else 0.0
                row_data = {
                    "Dataset": dataset,
                    "Method": method,
                    f"{selected_metric}_group_mean": mean_val,
                    f"{selected_metric}_group_std": std_val,
                }
                all_results.append(row_data)
                row_str = f"| {method:<20} | {mean_val:<35.4f} | {std_val:<15.4f} |"
                print(row_str)
            else:
                averages = {
                    selected_metric: (sums[selected_metric] / counts[selected_metric]) if counts[selected_metric] > 0 else 0.0
                }
                row_data = {
                    "Dataset": dataset,
                    "Method": method,
                    **averages
                }
                all_results.append(row_data)
                row_str = f"| {method:<20} | {averages[selected_metric]:<55.4f} |"
                print(row_str)

    csv_path = "set_level_lexical_diversity_summary.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        headers = [
            "Dataset",
            "Method",
            selected_metric,
            f"{selected_metric}_group_mean",
            f"{selected_metric}_group_std",
        ]
        f.write(",".join(headers) + "\n")
        
        for res in all_results:
            metric_value = res.get(selected_metric, "N/A")
            metric_str = f"{metric_value:.4f}" if isinstance(metric_value, (int, float)) else str(metric_value)
            metric_group_mean = res.get(f"{selected_metric}_group_mean", "N/A")
            metric_group_std = res.get(f"{selected_metric}_group_std", "N/A")
            metric_group_mean_str = f"{metric_group_mean:.4f}" if isinstance(metric_group_mean, (int, float)) else str(metric_group_mean)
            metric_group_std_str = f"{metric_group_std:.4f}" if isinstance(metric_group_std, (int, float)) else str(metric_group_std)
            row = [
                res["Dataset"], 
                res["Method"], 
                metric_str,
                metric_group_mean_str,
                metric_group_std_str,
            ]
            f.write(",".join(row) + "\n")
            
    print("\n" + "="*90)
    print(f"Summary successfully saved to '{csv_path}'")
    print("="*90)

if __name__ == "__main__":
    main()
