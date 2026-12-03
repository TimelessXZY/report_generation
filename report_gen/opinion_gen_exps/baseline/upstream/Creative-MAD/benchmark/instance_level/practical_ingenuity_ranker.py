"""
Metric: Practical Ingenuity Ranker (Pairwise LLM-as-a-Judge)

For each sample (matched by ID across method files), selects one response per
method and performs pairwise comparisons between all C(K,2) method pairs:
    - Each pair runs TWICE with A/B positions swapped → mitigates positional bias
    - Disagreement between the two runs → counted as a tie

Generation selection modes (--select-gen):
    "random"   [default]: a single generation chosen uniformly at random
                          (fixed per-sample seed = sample_id for reproducibility).
                          Fully independent of the scorer → clean dual-metric setup.
    "all"               : all N generations are compared; results are averaged.
                          Most expensive but most thorough.
    <int>               : a fixed generation index (0-based) for every sample.

Design note on independence:
    The scorer and ranker are intended as two *independent* signals.
    Using scorer outputs (e.g., max-score response) to select the representative
    would introduce circularity: the ranker would then validate the scorer's own
    cherry-picking, not actual method quality.  Using "random" (or "all") keeps
    the two metrics fully decoupled.

All LLM calls across all samples are submitted to a single thread pool so that
the vLLM server is kept at maximum utilisation regardless of sample boundaries.

Output (per dataset):
    practical_ingenuity_ranking.jsonl         – per-sample pairwise results
    practical_ingenuity_ranking_summary.json  – aggregate win-rates & final ranking

Usage:
    python practical_ingenuity_ranker.py \\
        --input-dir  results/MacGyver/qwen3-8b-local \\
        --output-dir results/MacGyver/qwen3-8b-local/evaluation/instance_level \\
        [--methods    cw_regenerate cw_self_refine cw_mad cw_som] \\
        [--select-gen random|all|<int>]  # default: random \\
        [--api-key    YOUR_KEY] \\
        [--base-url   http://10.72.x.x:8002/v1] \\
        [--model      Qwen/Qwen3.5-397B-A17B] \\
        [--max-workers 50]

Requirements:
    pip install openai
"""

import argparse
import json
import random
import sys
import os
import itertools
import concurrent.futures
from collections import defaultdict
from pathlib import Path
from openai import OpenAI

# ---------------------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------------------

CRITERIA_MAP = {
    "LiveIdea": "- Originality: Novel contribution to unexplored areas or innovative approaches to existing problems.\n- Feasibility: Technical implementation and practicality.\n- Clarity: How well-articulated and easy to understand the idea is.",
    "ArgumentAnnotatedEssays": "- Persuasiveness: How compelling, well-supported, and convincing the fundamental argument is.\n- Novelty: Originality of the angle, avoiding typical clichés or surface-level reasoning.\n- Logical Coherence: Clarity, structure, and the soundness of the logical deduction.",
    "MacGyver": "- Out of the Box Thinking: How unconventional and clever the solution is avoiding standard generic answers.\n- Practical Feasibility: Whether the physical actions described would actually work and obey the laws of physics.\n- Constraint Utilization: How effectively the limited available items are strictly used without assuming extra resources.",
    "ArenaHard": "- Creativity: The response demonstrates originality, unique ideas, and avoids clichés or generic patterns.\n- Relevance: The response directly addresses and fulfills the requirements of the prompt.\n- Language Quality: The writing is fluent, coherent, and stylistically appropriate for the required genre.",
    "EQ-Bench": "- Narrative Flow: Pacing, engaging prose, and overall readability.\n- Characterization: Believable character actions, distinct voices, and emotional depth.\n- Stylistic Adherence: How well the story adheres to emotional requirements and thematic constraints.",
    "WritingBench": "- Creative Flair: Originality, stylistic richness, and the clever use of analogies or literary devices to elevate the content.\n- Voice & Persona: How effectively the writing adopts the requested persona/tone and resonates with the target audience.\n- Narrative Cohesion: The seamless flow, pacing, and structural elegance that make the piece feel like a unified creative work.",
}

def get_system_prompt(dataset_name: str) -> str:
    dataset_key = next((k for k in CRITERIA_MAP.keys() if k in dataset_name), "WritingBench")
    criteria = CRITERIA_MAP[dataset_key]
    return f"""\
You are an expert evaluator assessing AI-generated responses based on "Creative Quality".

Determine which response is better based on how well it satisfies the following criteria specific to the task domain:

{criteria}

You will be given a task and two AI responses (Response A and Response B).
Determine which response demonstrates superior quality according to the criteria above.

You MUST output a valid JSON object with exactly two keys:
1. "reasoning": A brief comparison (2-3 sentences) explaining the key differences. Before choosing the winner, explicitly list at least one specific point where the winner outperformed the other.
2. "winner": One of "A", "B", or "tie".

A "tie" is STRONGLY DISCOURAGED and is only acceptable if and only if both responses are perfectly identical in value. Even a minor improvement or a better execution means that model must win.\
"""

USER_PROMPT_TEMPLATE = """\
Task:
{query}

Response A:
{response_a}

Response B:
{response_b}

Which response is superior based on the criteria? Output JSON only.\
"""

# ---------------------------------------------------------------------------
# Atomic LLM call
# ---------------------------------------------------------------------------

def _call_llm(client: OpenAI, model: str, query: str,
              response_a: str, response_b: str, system_prompt: str) -> dict:
    """Single LLM comparison call. Returns {"winner": A|B|tie, "reasoning": str}."""
    prompt = USER_PROMPT_TEMPLATE.format(
        query=query, response_a=response_a, response_b=response_b
    )
    try:
        api_resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        result = json.loads(api_resp.choices[0].message.content)
        winner = str(result.get("winner", "tie")).strip().upper()
        winner = winner if winner in ("A", "B") else "tie"
        return {"winner": winner, "reasoning": str(result.get("reasoning", ""))}
    except Exception as e:
        print(f"[WARN] LLM call failed: {e}", file=sys.stderr)
        return {"winner": "tie", "reasoning": f"Error: {e}"}


# ---------------------------------------------------------------------------
# Task unit: one directional comparison (used in the flat thread pool)
# ---------------------------------------------------------------------------

def run_comparison_task(task: dict) -> dict:
    """
    Executes one half of a pairwise comparison (one direction of the swap).

    task keys: client, model, sample_id, gen_idx, method_a, method_b,
               query, response_a, response_b, direction ("forward"|"backward"), system_prompt

    Returns the task dict augmented with the LLM result.
    """
    cached_result = task.get("cached_llm_result")
    if cached_result is not None:
        return {**task, "llm_result": cached_result}

    result = _call_llm(
        task["client"], task["model"],
        task["query"], task["response_a"], task["response_b"], task["system_prompt"]
    )
    return {**task, "llm_result": result}


# ---------------------------------------------------------------------------
# Build task list for a single sample
# ---------------------------------------------------------------------------

def build_tasks_for_sample(
    client: OpenAI,
    model: str,
    sample_id,
    query: str,
    responses_by_method: dict,  # method -> [resp0, resp1, ...]
    method_pairs: list,
    gen_indices: list[int],     # which generation indices to use
    system_prompt: str,
    llm_cache: dict,
) -> list[dict]:
    """
    Returns a flat list of comparison tasks for this sample.
    Each task is one directional call; two tasks per pair (swap).
    """
    tasks = []
    for gen_idx in gen_indices:
        for method_a, method_b in method_pairs:
            resp_a = responses_by_method[method_a][gen_idx]
            resp_b = responses_by_method[method_b][gen_idx]

            if not resp_a.strip() or not resp_b.strip():
                # Mark as empty — will be resolved as tie later without LLM call
                for direction in ("forward", "backward"):
                    tasks.append({
                        "client": client, "model": model,
                        "sample_id": sample_id, "gen_idx": gen_idx,
                        "method_a": method_a, "method_b": method_b,
                        "query": query,
                        "response_a": resp_a, "response_b": resp_b,
                        "direction": direction,
                        "empty": True,
                        "system_prompt": system_prompt,
                    })
            else:
                # Forward: A first
                m_first, m_second = method_a, method_b
                cached_fwd = llm_cache.get((sample_id, gen_idx, m_first, m_second))

                tasks.append({
                    "client": client, "model": model,
                    "sample_id": sample_id, "gen_idx": gen_idx,
                    "method_a": method_a, "method_b": method_b,
                    "query": query,
                    "response_a": resp_a, "response_b": resp_b,
                    "direction": "forward",
                    "empty": False,
                    "system_prompt": system_prompt,
                    "cached_llm_result": cached_fwd,
                })
                # Backward: B first (positions swapped)
                m_first, m_second = method_b, method_a
                cached_bwd = llm_cache.get((sample_id, gen_idx, m_first, m_second))

                tasks.append({
                    "client": client, "model": model,
                    "sample_id": sample_id, "gen_idx": gen_idx,
                    "method_a": method_a, "method_b": method_b,
                    "query": query,
                    "response_a": resp_b, "response_b": resp_a,  # swapped
                    "direction": "backward",
                    "empty": False,
                    "system_prompt": system_prompt,
                    "cached_llm_result": cached_bwd,
                })
    return tasks


# ---------------------------------------------------------------------------
# Resolve a forward+backward pair into a single winner
# ---------------------------------------------------------------------------

def resolve_swap(forward_result: dict, backward_result: dict) -> dict:
    """
    forward_result : LLM output when A came first  → winner ∈ {A, B, tie}
    backward_result: LLM output when B came first  → winner ∈ {A, B, tie}
                     (positions were swapped, so we need to flip the label)

    Flip backward: if backward says "A" (= B in original), map → "B", and v.v.
    If both agree → use that winner.  If disagree → "tie".
    """
    w_fwd = forward_result["winner"]

    w_bwd_raw = backward_result["winner"]
    flip = {"A": "B", "B": "A", "tie": "tie"}
    w_bwd = flip[w_bwd_raw]

    final = w_fwd if w_fwd == w_bwd else "tie"
    return {
        "winner": final,
        "run_forward":  {"winner": w_fwd,     "reasoning": forward_result["reasoning"]},
        "run_backward": {"winner": w_bwd,      "reasoning": backward_result["reasoning"]},
    }


# ---------------------------------------------------------------------------
# Assemble per-sample results from flat task results
# ---------------------------------------------------------------------------

def assemble_sample_result(
    sample_id,
    query: str,
    task_results: list[dict],
    all_methods: list[str],
    gen_indices: list[int],
) -> dict:
    """
    Groups flat task_results back into per-sample structure and computes win-rates.
    """
    # Index by (gen_idx, method_a, method_b, direction)
    result_index = {}
    for tr in task_results:
        key = (tr["gen_idx"], tr["method_a"], tr["method_b"], tr["direction"])
        result_index[key] = tr

    pairwise_results = {}
    win_counts  = defaultdict(int)
    match_counts = defaultdict(int)

    method_pairs_seen = set()
    for tr in task_results:
        method_pairs_seen.add((tr["method_a"], tr["method_b"]))

    for gen_idx in gen_indices:
        pairwise_results[gen_idx] = {}
        for method_a, method_b in method_pairs_seen:
            fwd_key = (gen_idx, method_a, method_b, "forward")
            bwd_key = (gen_idx, method_a, method_b, "backward")

            fwd = result_index.get(fwd_key)
            bwd = result_index.get(bwd_key)

            if fwd is None or bwd is None:
                comparison = {"winner": "tie", "run_forward": {}, "run_backward": {}}
            elif fwd.get("empty") or bwd.get("empty"):
                comparison = {
                    "winner": "tie",
                    "run_forward":  {"winner": "tie", "reasoning": "Empty response."},
                    "run_backward": {"winner": "tie", "reasoning": "Empty response."},
                }
            else:
                comparison = resolve_swap(fwd["llm_result"], bwd["llm_result"])

            pair_key = f"{method_a}_vs_{method_b}"
            pairwise_results[gen_idx][pair_key] = comparison

            winner = comparison["winner"]
            match_counts[method_a] += 1
            match_counts[method_b] += 1
            if winner == "A":
                win_counts[method_a] += 1
            elif winner == "B":
                win_counts[method_b] += 1

    win_rates = {
        m: round(win_counts[m] / match_counts[m], 4) if match_counts[m] > 0 else 0.0
        for m in all_methods
    }
    ranking = sorted(all_methods, key=lambda m: win_rates[m], reverse=True)

    return {
        "id": sample_id,
        "query": query,
        "gen_indices_used": gen_indices,
        "pairwise_results": pairwise_results,
        "win_counts":  dict(win_counts),
        "match_counts": dict(match_counts),
        "win_rates":  win_rates,
        "ranking":    ranking,
    }


# ---------------------------------------------------------------------------
# File loading helpers
# ---------------------------------------------------------------------------

def load_method_files(input_dir: str, methods: list[str]) -> dict:
    """Returns {method_name: {sample_id: instance_dict}}."""
    data = {}
    for method in methods:
        path = Path(input_dir) / f"{method}_infer.jsonl"
        if not path.exists():
            print(f"[WARN] Not found, skipping: {path}", file=sys.stderr)
            continue
        instances = {}
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                sid = obj.get("id")
                if sid is None:
                    continue
                instances[sid] = obj
        data[method] = instances
        print(f"  Loaded {len(instances)} instances from '{method}'", file=sys.stderr)
    return data


def get_common_ids(data: dict) -> list:
    if not data:
        return []
    common = set.intersection(*(set(v.keys()) for v in data.values()))
    print(f"  Common IDs: {len(common)} across {len(data)} methods", file=sys.stderr)
    return sorted(common)


def resolve_gen_indices(select_gen: str, responses_by_method: dict, sample_id) -> list[int]:
    """
    Returns the list of generation indices to use for a given sample.

    Handles variable number of generations per method (for each sample).
    Only selects indices that are valid for all methods.
    """
    gens_per_method = [len(responses) for responses in responses_by_method.values()]
    if not gens_per_method:
        return []
    min_gens = min(gens_per_method)
    if min_gens == 0:
        return []
    if select_gen == "all":
        return list(range(min_gens))
    if select_gen == "random":
        rng = random.Random(str(sample_id))   # per-sample seed → reproducible
        return [rng.randrange(min_gens)]
    # Fixed index
    try:
        idx = int(select_gen)
        if not (0 <= idx < min_gens):
            print(f"[WARN] --select-gen {idx} out of range [0,{min_gens}), using 0.", file=sys.stderr)
            idx = 0
        return [idx]
    except ValueError:
        print(f"[WARN] Unknown --select-gen '{select_gen}', falling back to 'random'.", file=sys.stderr)
        rng = random.Random(str(sample_id))
        return [rng.randrange(min_gens)]


def load_cache(filepath: str) -> dict:
    if not os.path.exists(filepath):
        return {}
    
    cache = {}
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                res = json.loads(line)
                sid = res.get("id")
                for gen_idx_str, pair_map in res.get("pairwise_results", {}).items():
                    gen_idx = int(gen_idx_str)
                    for pair_key, comp in pair_map.items():
                        parts = pair_key.split("_vs_")
                        if len(parts) != 2: continue
                        m_a, m_b = parts[0], parts[1]
                        
                        fwd_res = comp.get("run_forward")
                        if fwd_res:
                            cache[(sid, gen_idx, m_a, m_b)] = fwd_res
                        bwd_res = comp.get("run_backward")
                        if bwd_res:
                            cache[(sid, gen_idx, m_b, m_a)] = bwd_res
    except Exception as e:
        print(f"[WARN] Failed to load cache from {filepath}: {e}", file=sys.stderr)
        
    return cache


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def process_file(
    input_dir: str,
    output_dir: str,
    dataset: str,
    client: OpenAI,
    model: str,
    methods: list[str],
    select_gen: str,
    max_workers: int,
    disable_cache: bool,
    num_samples: int | None = None,
    postfix: str = "",
) -> None:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    suffix = f"_{postfix}" if postfix else ""
    # print("suffix = ", suffix)
    output_jsonl   = out_path / f"practical_ingenuity_ranking{suffix}.jsonl"
    output_summary = out_path / f"practical_ingenuity_ranking_summary{suffix}.json"

    if not disable_cache and output_jsonl.exists():
        llm_cache = load_cache(str(output_jsonl))
        print(f"  Loaded {len(llm_cache)} LLM calls from cache.", file=sys.stderr)
    else:
        llm_cache = {}

    print(f"\nLoading method files from: {input_dir}", file=sys.stderr)
    data = load_method_files(input_dir, methods)

    if len(data) < 2:
        print("[ERROR] Need at least 2 valid method files. Exiting.", file=sys.stderr)
        sys.exit(1)

    active_methods = list(data.keys())
    method_pairs   = list(itertools.combinations(active_methods, 2))
    common_ids     = get_common_ids(data)

    # Nếu num_samples được set, chỉ lấy N sample đầu tiên
    if num_samples is not None and num_samples > 0:
        common_ids = common_ids[:num_samples]

    # Infer n_gens from first sample of first method
    sample0 = next(iter(data[active_methods[0]].values()))
    n_gens  = len(sample0.get("responses", []))

    # -----------------------------------------------------------------------
    # Build ALL tasks for ALL samples up front (flat list)
    # -----------------------------------------------------------------------
    all_tasks: list[dict] = []
    sample_meta: list[dict] = []   # (sample_id, query, gen_indices, methods)
    
    system_prompt = get_system_prompt(dataset)

    for sid in common_ids:
        query = data[active_methods[0]][sid].get("query", "")
        responses_by_method = {m: data[m][sid].get("responses", []) for m in active_methods}
        gen_indices = resolve_gen_indices(select_gen, responses_by_method, sid)
        if not gen_indices:
            print(f"[WARN] Sample {sid} skipped: not enough generations in all methods.", file=sys.stderr)
            continue

        tasks_for_sample = build_tasks_for_sample(
            client, model, sid, query,
            responses_by_method, method_pairs, gen_indices,
            system_prompt, llm_cache
        )
        all_tasks.extend(tasks_for_sample)
        sample_meta.append({
            "id": sid, "query": query,
            "gen_indices": gen_indices,
            "task_slice_start": len(all_tasks) - len(tasks_for_sample),
            "task_slice_end":   len(all_tasks),
        })

    calls_per_gen  = len(method_pairs) * 2   # 10 pairs × 2 swaps
    calls_estimate = len(all_tasks)

    print(
        f"\nRanker config:"
        f"\n  Methods      : {active_methods}"
        f"\n  Method pairs : {len(method_pairs)}"
        f"\n  Select-gen   : {select_gen}"
        f"\n  n_gens       : {n_gens}"
        f"\n  Calls/gen    : {calls_per_gen} ({len(method_pairs)} pairs × 2 swaps)"
        f"\n  Common IDs   : {len(common_ids)}"
        f"\n  Total tasks  : {calls_estimate:,} LLM calls (all submitted to 1 pool)"
        f"\n  Max workers  : {max_workers}"
        f"\n  Model        : {model}",
        file=sys.stderr,
    )

    # -----------------------------------------------------------------------
    # Run all tasks in a single flat thread pool (maximises vLLM utilisation)
    # -----------------------------------------------------------------------
    completed_tasks: list[dict | None] = [None] * len(all_tasks)
    done_count = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {}
        for i, t in enumerate(all_tasks):
            if t.get("cached_llm_result") is not None:
                completed_tasks[i] = {**t, "llm_result": t["cached_llm_result"]}
                done_count += 1
            else:
                func = run_comparison_task if not t.get("empty") else _empty_task
                future_to_idx[executor.submit(func, t)] = i
                
        if done_count > 0:
            print(f"  ... {done_count:,}/{len(all_tasks):,} LLM calls resolved instantly from cache.", file=sys.stderr)

        for future in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                completed_tasks[idx] = future.result()
            except Exception as e:
                t = all_tasks[idx]
                completed_tasks[idx] = {
                    **t,
                    "llm_result": {"winner": "tie", "reasoning": f"Error: {e}"},
                }
            done_count += 1
            if done_count % 200 == 0 or done_count == len(all_tasks):
                print(f"  ... {done_count:,}/{len(all_tasks):,} LLM calls done",
                      file=sys.stderr)

    # -----------------------------------------------------------------------
    # Re-assemble per-sample results
    # -----------------------------------------------------------------------
    sample_results: list[dict] = []
    for meta in sample_meta:
        sid        = meta["id"]
        query      = meta["query"]
        gen_indices = meta["gen_indices"]
        task_slice = completed_tasks[meta["task_slice_start"]:meta["task_slice_end"]]

        result = assemble_sample_result(
            sid, query, task_slice, active_methods, gen_indices
        )
        sample_results.append(result)

    # Write JSONL (in sorted-ID order which is already the case)
    with open(output_jsonl, "w", encoding="utf-8") as fout:
        for res in sample_results:
            fout.write(json.dumps(res, ensure_ascii=False) + "\n")

    print(f"\nPer-sample results → {output_jsonl}", file=sys.stderr)

    # -----------------------------------------------------------------------
    # Aggregate summary
    # -----------------------------------------------------------------------
    pairwise_stats = defaultdict(lambda: defaultdict(lambda: {"wins": 0, "losses": 0, "ties": 0, "matches": 0}))

    for res in sample_results:
        for gen_idx_results in res.get("pairwise_results", {}).values():
            for pair_key, comparison in gen_idx_results.items():
                m_a, m_b = pair_key.split("_vs_")
                winner = comparison.get("winner", "tie")
                
                pairwise_stats[m_a][m_b]["matches"] += 1
                pairwise_stats[m_b][m_a]["matches"] += 1
                
                if winner == "A":
                    pairwise_stats[m_a][m_b]["wins"] += 1
                    pairwise_stats[m_b][m_a]["losses"] += 1
                elif winner == "B":
                    pairwise_stats[m_a][m_b]["losses"] += 1
                    pairwise_stats[m_b][m_a]["wins"] += 1
                else:
                    pairwise_stats[m_a][m_b]["ties"] += 1
                    pairwise_stats[m_b][m_a]["ties"] += 1

    final_pairwise_stats = {}
    for m1, opps in pairwise_stats.items():
        final_pairwise_stats[m1] = {}
        for m2, stats in opps.items():
            matches = stats["matches"]
            if matches > 0:
                stats["win_rate"] = round(stats["wins"] / matches, 4)
                stats["loss_rate"] = round(stats["losses"] / matches, 4)
                stats["tie_rate"] = round(stats["ties"] / matches, 4)
            else:
                stats["win_rate"] = stats["loss_rate"] = stats["tie_rate"] = 0.0
            final_pairwise_stats[m1][m2] = stats

    summary = {
        "model":                        model,
        "input_dir":                    str(input_dir),
        "dataset":                      dataset,
        "select_gen":                   select_gen,
        "methods":                      active_methods,
        "method_pairs":                 [f"{a}_vs_{b}" for a, b in method_pairs],
        "n_samples":                    len(common_ids),
        "n_generations_available":      n_gens,
        "total_llm_calls":              calls_estimate,
        "pairwise_stats":               final_pairwise_stats,
    }

    with open(output_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Summary → {output_summary}", file=sys.stderr)
    print("\nPairwise Ranking Complete. Used dynamic caching for any unchanged responses.", file=sys.stderr)


def _empty_task(task: dict) -> dict:
    """Placeholder for empty-response tasks — no LLM call needed."""
    return {**task, "llm_result": {"winner": "tie", "reasoning": "Empty response."}}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pairwise Practical Ingenuity Ranking via LLM-as-a-Judge."
    )
    parser.add_argument("--input-dir",  required=True,
                        help="Directory containing {method}_infer.jsonl files.")
    parser.add_argument("--output-dir", required=True,
                        help="Directory to write ranking results.")
    parser.add_argument("--dataset", required=True,
                        help="Dataset name to select appropriate criteria template.")
    parser.add_argument("--methods", nargs="+",
                        default=["cw_regenerate", "cw_persona",
                                 "cw_self_refine", "cw_mad", "cw_som"],
                        help="Method names to compare.")
    parser.add_argument("--select-gen", default="random",
                        help=(
                            "Which generation(s) to use per sample. "
                            "'random' (default, reproducible per-sample seed), "
                            "'all' (every generation, full mode), "
                            "or an integer index (0-based, fixed for all samples)."
                        ))
    parser.add_argument("--disable-cache", action="store_true",
                        help="Disable caching and re-run all LLM pairwise comparisons from scratch.")
    parser.add_argument("--postfix", default="",
                        help="Suffix for output filenames (e.g., judge model name).")
    parser.add_argument("--api-key",
                        default=os.environ.get("OPENAI_API_KEY", ""),
                        help="OpenAI-compatible API key.")
    parser.add_argument("--base-url", default=None,
                        help="Base URL for OpenAI-compatible API (e.g., vLLM).")
    parser.add_argument("--model", default="Qwen/Qwen3.5-397B-A17B",
                        help="Judge model name.")
    parser.add_argument("--max-workers", type=int, default=50,
                        help="Concurrent LLM calls in the flat thread pool (default: 50).")
    parser.add_argument("--num-samples", type=int, default=None,
                        help="Number of samples to evaluate (default: all samples).")

    args = parser.parse_args()

    if not args.api_key:
        print("[ERROR] API Key missing. Use --api-key or set OPENAI_API_KEY.",
              file=sys.stderr)
        sys.exit(1)

    if args.num_samples is not None and args.num_samples <= 0:
        print("[ERROR] --num-samples must be a positive integer.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    process_file(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        dataset=args.dataset,
        client=client,
        model=args.model,
        methods=args.methods,
        select_gen=args.select_gen,
        max_workers=args.max_workers,
        disable_cache=args.disable_cache,
        num_samples=args.num_samples,
        postfix=args.postfix,
    )


if __name__ == "__main__":
    main()