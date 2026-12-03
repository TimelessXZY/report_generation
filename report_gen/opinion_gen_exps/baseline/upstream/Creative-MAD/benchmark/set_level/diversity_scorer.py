"""
Semantic Diversity Score (The Vendi Score)

Uses SentenceTransformers for embeddings.
Calculates the Vendi Score, the effective number of diverse generations in a set,
using the entropy of the eigenvalues of the cosine similarity matrix.

Outputs an additional attribute to each JSONL line:
  ``vendi_score`` – float, effective number of distinct generation types (1 to N).
                               The higher, the more diverse.

Usage:
    python diversity_scorer.py \
        --input  path/to/input.jsonl \
        --output path/to/output.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from transformers import AutoModel


def _is_jina_v3(model_name: str) -> bool:
    return model_name.startswith("jinaai")


def process_file(
    input_path: str,
    output_path: str,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    task: str = "text-matching",
    num_generations: int = 5,
    group_size: int = None,
    verbose: bool = False,
) -> None:
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {model_name} ...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if _is_jina_v3(model_name):
        # Jina v3 needs custom remote code for model architecture.
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(device)
        model.eval()
    else:
        model = SentenceTransformer(model_name, device=device)

    lines = [l.strip() for l in in_path.read_text("utf-8").splitlines() if l.strip()]
    print(f"Calculating Vendi Score for {len(lines)} instances (num_generations={num_generations}, group_size={group_size}) ...")

    # Print a quick summary of num responses per instance before processing
    gen_counts = []
    for l in lines:
        try:
            d = json.loads(l)
            gen_counts.append(len(d.get("responses", [])))
        except Exception:
            gen_counts.append(0)
    if gen_counts:
        import numpy as np_pre
        print(f"  Responses per sample — min: {min(gen_counts)}, max: {max(gen_counts)}, mean: {np_pre.mean(gen_counts):.1f}")
        if group_size:
            # In group mode: use all responses (num_generations cap is ignored)
            effective = max(gen_counts)
            n_groups = effective // group_size
            remainder = effective % group_size
            print(f"  Group mode: using ALL {effective} responses, group_size={group_size} → ~{n_groups} full group(s) per sample" +
                  (f" + 1 partial group of {remainder}" if remainder else ""))
            if n_groups < 2:
                print(f"  ⚠️  WARNING: Only {n_groups} group(s) per sample → std will be 0! "
                      f"You need at least 2 full groups. "
                      f"Make sure total responses >= {group_size * 2} (currently max={effective}).")
        else:
            effective_cap = num_generations if num_generations > 0 else None
            eff_min = min(min(gen_counts), effective_cap) if effective_cap else min(gen_counts)
            eff_max = min(max(gen_counts), effective_cap) if effective_cap else max(gen_counts)
            print(f"  After num_generations cap={num_generations}: effective min={eff_min}, max={eff_max}")


    import numpy as np

    def vendi_score_from_responses(responses):
        if len(responses) > 1:
            # Get embeddings
            if _is_jina_v3(model_name):
                encode_kwargs = {}
                if task:
                    encode_kwargs["task"] = task
                embeddings = model.encode(responses, **encode_kwargs)
            else:
                embeddings = model.encode(responses, convert_to_tensor=False)
            # Convert to torch tensor for pairwise distance calculation
            emb_tensor = torch.tensor(embeddings, dtype=torch.float32).to(device)
            # Cosine Similarity: Normalize and compute dot product
            emb_tensor = F.normalize(emb_tensor, p=2, dim=1)
            similarity_matrix = torch.mm(emb_tensor, emb_tensor.T)
            # --- Vendi Score Calculation ---
            n_samples = similarity_matrix.shape[0]
            kernel_matrix = similarity_matrix / float(n_samples)
            eigenvalues = torch.linalg.eigvalsh(kernel_matrix)
            eigenvalues = eigenvalues[eigenvalues > 0]
            entropy = -torch.sum(eigenvalues * torch.log(eigenvalues))
            score = torch.exp(entropy).item()
        else:
            score = 1.0
        return score

    with out_path.open("w", encoding="utf-8") as fout:
        for idx, line in enumerate(lines):
            instance = json.loads(line)
            responses = instance.get("responses", [])
            total_in_file = len(responses)
            if group_size is not None and group_size > 0:
                # In group mode: use ALL responses, do NOT cap by num_generations
                pass
            elif num_generations > 0:
                responses = responses[:num_generations]

            if verbose:
                print(f"  [#{idx+1}] total responses in file: {total_in_file}, used: {len(responses)}")

            if group_size is not None and group_size > 0 and len(responses) > 1:
                group_scores = []
                for i in range(0, len(responses), group_size):
                    group = responses[i:i+group_size]
                    if len(group) > 1:
                        score = vendi_score_from_responses(group)
                    else:
                        score = 1.0
                    group_scores.append(score)
                instance["vendi_score_group_mean"] = float(np.mean(group_scores))
                instance["vendi_score_group_std"] = float(np.std(group_scores))
                instance["vendi_score_group_list"] = [round(s, 4) for s in group_scores]
                if verbose:
                    print(f"    groups: {len(group_scores)}, scores: {[round(s,4) for s in group_scores]}, mean={instance['vendi_score_group_mean']:.4f}, std={instance['vendi_score_group_std']:.4f}")
            else:
                score = vendi_score_from_responses(responses)
                instance["vendi_score"] = round(score, 4)
                if verbose:
                    print(f"    vendi_score={instance['vendi_score']}")

            fout.write(json.dumps(instance, ensure_ascii=False) + "\n")

            if (idx + 1) % 10 == 0 or (idx + 1) == len(lines):
                print(f"  ... {idx + 1}/{len(lines)} done", file=sys.stderr)

    print(f"Done. Results written to '{output_path}'.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute Semantic Diversity (Vendi Score) using SentenceTransformer/Jina v3."
    )
    parser.add_argument("--input", required=True, help="Input JSONL file path.")
    parser.add_argument("--output", required=True, help="Output JSONL file path.")
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model name (default: sentence-transformers/all-MiniLM-L6-v2). Other jinaai/jina-embeddings-v3, BAAI/bge-base-en-v1.5"
    )
    parser.add_argument(
        "--task",
        default="text-matching",
        choices=["text-matching", "separation", "classification", "retrieval.query", "retrieval.passage"],
        help="Optional task for jinaai/jina-embeddings-v3. Ignored for other models."
    )
    parser.add_argument(
        "--num-generations",
        type=int,
        default=0,
        help="Number of responses per instance used for diversity scoring. Default: 5. Set <=0 to use all responses."
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=None,
        help="If set, split responses into groups of this size, compute vendi score for each group, then report mean and std. Default: None (no grouping, original behavior)."
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-instance debug info: num responses, group scores, etc."
    )
    args = parser.parse_args()

    process_file(
        input_path=args.input,
        output_path=args.output,
        model_name=args.model,
        task=args.task,
        num_generations=args.num_generations,
        group_size=args.group_size,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
