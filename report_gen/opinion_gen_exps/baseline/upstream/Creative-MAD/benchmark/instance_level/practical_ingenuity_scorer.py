"""
Metric: Practical Ingenuity Score (LLM-as-a-Judge)

Scores each response using an LLM (via OpenAI API compatibility) based on 
Practical Ingenuity: Semantic depth and applicable novelty. 
A higher score indicates a brilliant, unconventional idea that remains logically 
sound and executable in reality.

Added attributes per instance:
  ``practical_ingenuity_scores`` – list[int], 1-10 score for each response.
  ``practical_ingenuity_reasons`` – list[str], the rationale behind each score.

Usage:
    python practical_ingenuity_scorer.py \
        --input path/to/scored.jsonl \
        --output path/to/final_scored.jsonl \
        --api-key YOUR_API_KEY \
        [--base-url https://api.openai.com/v1] \
        [--model gpt-5.4] \
        [--max-workers 10]

Requirements:
    pip install openai pydantic
"""

import argparse
import json
import sys
import os
import concurrent.futures
from pathlib import Path
from openai import OpenAI

# ---------------------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------------------

PROMPT_TEMPLATES = {
    "LiveIdea": """You are a cynical and world-class expert evaluator of scientific innovation. You are bored by standard AI-generated summaries and are looking for genuinely groundbreaking frontiers.

The user's query provides a KEYWORD. The proposed idea MUST address a meaningful problem related to that keyword with high "Practical Ingenuity".

You will assess the response on three key dimensions using a STRICT 1-10 scale:

1. originality: Does it offer a novel, non-obvious contribution? Scores of 7+ are reserved for ideas that go beyond standard textbook knowledge or common AI patterns.
2. feasibility: Scientific validity and technical implementation. A brilliant idea that violates physics or logic should be penalized here.
3. clarity: Structural elegance and the ability to communicate complex innovation simply.

SCORING GUIDELINES (BE STRICT):
- 1-3 (Poor): Irrelevant, logically flawed, or purely superficial. 
- 4-5 (Baseline): Technically correct and safe, but "standard" and lacking any significant creative spark. This is the default for most AI-generated responses.
- 6-7 (Above Average): Shows a specific, clever angle or an unconventional but viable application.
- 8-10 (Exceptional): Truly ingenious, transformative, and non-obvious thinking that demonstrates professional-level scientific insight.

If the idea is completely irrelevant to the provided keyword, assign a score of 1-2 across all dimensions.

Your response MUST be a valid JSON object. 
{
    "analysis": "<brief analysis, specifically explaining why the idea is or isn't innovative>",
    "scores": {
        "originality": <int>,
        "feasibility": <int>,
        "clarity": <int>
    }
}""",
    
    "ArgumentAnnotatedEssays": """You are an expert debate judge and rhetorician evaluating argument generation. You will assess the response on three key dimensions:

1. persuasiveness: How compelling, well-supported, and convincing the fundamental argument is.
2. novelty: Originality of the angle, avoiding typical clichés or surface-level reasoning.
3. logical_coherence: Clarity, structure, and the soundness of the logical deduction.

Your response MUST be a valid JSON object. First, provide your brief analysis (less than 100 words) of the argument. Then, inside a "scores" object, provide a score from 1 to 10 for each dimension where 1-3 = poorly reasoned, 4-6 = standard argument, 7-10 = highly compelling and insightful.

Example format:
{
    "analysis": "<your brief analysis here>",
    "scores": {
        "persuasiveness": <score>,
        "novelty": <score>,
        "logical_coherence": <score>
    }
}""",

    "MacGyver": """You are an expert evaluator assessing creative problem-solving in extreme constraint scenarios. You will assess the proposed solution on three key dimensions:

1. out_of_the_box_thinking: How unconventional and clever the solution is avoiding standard generic answers.
2. practical_feasibility: Whether the physical actions described would actually work and obey the laws of physics.
3. constraint_utilization: How effectively the limited available items are strictly used without assuming extra resources.

Your response MUST be a valid JSON object. First, provide your brief analysis (less than 100 words) of the solution. Then, inside a "scores" object, provide a score from 1 to 10 for each dimension where 1-3 = hallucinatory/boring, 4-6 = works but basic, 7-10 = highly ingenious and viable.

Example format:
{
    "analysis": "<your brief analysis here>",
    "scores": {
        "out_of_the_box_thinking": <score>,
        "practical_feasibility": <score>,
        "constraint_utilization": <score>
    }
}""",

    "EQ-Bench": """You are a discerning literary critic assessing creative storytelling. You will assess the narrative on three key dimensions:

1. narrative_flow: Pacing, engaging prose, and overall readability.
2. characterization: Believable character actions, distinct voices, and emotional depth.
3. stylistic_adherence: How well the story adheres to emotional requirements and thematic constraints.

Your response MUST be a valid JSON object. First, provide your brief analysis (less than 100 words) of the literary piece. Then, inside a "scores" object, provide a score from 1 to 10 for each dimension where 1-3 = amateurish/clunky, 4-6 = standard writing, 7-10 = masterfully written and evocative.

Example format:
{
    "analysis": "<your brief analysis here>",
    "scores": {
        "narrative_flow": <score>,
        "characterization": <score>,
        "stylistic_adherence": <score>
    }
}""",

    "ArenaHard": """You are an expert judge evaluating creative writing responses. Assess the response on three key dimensions using a STRICT 1-10 scale:

1. creativity: The response demonstrates originality, unique ideas, and avoids clichés or generic patterns.
2. relevance: The response directly addresses and fulfills the requirements of the prompt.
3. language_quality: The writing is fluent, coherent, and stylistically appropriate for the genre (e.g., poetry, rap, dialogue, etc.).

SCORING GUIDELINES (BE STRICT):
- 1-3 (Poor): Off-topic, generic, or poorly written. Lacks creativity or fails to address the prompt.
- 4-5 (Baseline): Adequate and relevant, but not particularly creative or polished. May have minor language issues.
- 6-7 (Above Average): Shows clear creativity, good relevance, and strong language use.
- 8-10 (Exceptional): Highly original, perfectly fits the prompt, and is masterfully written.

If the response is completely irrelevant or empty, assign a score of 1-2 across all dimensions.

Your response MUST be a valid JSON object.
{
    "analysis": "<brief analysis, specifically explaining strengths and weaknesses>",
    "scores": {
        "creativity": <int>,
        "relevance": <int>,
        "language_quality": <int>
    }
}"""
}

USER_PROMPT_TEMPLATE = """Task Query:
{query}

AI Generated Response:
{response}

Evaluate the response based on the criteria. Output JSON format only.
"""

WRITINGBENCH_SYSTEM_PROMPT = """You are an expert evaluator with extensive experience in evaluating response of given query."""

WRITINGBENCH_EVALUATE_PROMPT = """Evaluate the Response based on the Query and Criteria provided following the Scoring Rules.

** Scoring Rules **

"1-2": "Low score description: Critical deficiencies and major issues that prevent adequate functionality.",
"3-4": "Below average score description: Lacking with noticeable shortcomings that impact overall effectiveness and require improvement.",
"5-6": "Average score description: Adequate but not exemplary, Baseline performance that meets essential requirements. Most models may achieve this score.",
"7-8": "Above average score description: Strong performance characterized by competent execution, though minor refinements are needed to achieve excellence.",
"9-10": "High score description: Exceptional performance with all aspects optimally addressed, demonstrating superior effectiveness and quality without any flaws."

-Provide reasons for each score by indicating specific strengths or deficiencies within the Response. Reference exact text passages to justify the score, ensuring that each reason is concrete and aligns with the criteria requirements while highlighting key gaps from the ideal answer.

-Be very STRICT and do not be misled by format or length; ensure that the Response is thoroughly evaluated beyond superficial appearances.

-Carefully discern whether the content of the Response is an illusion, appearing substantial but actually entirely fabricated.

-Sometimes the model may only provide an introduction or an overview without truly completing the query, which should be considered a failed response. Carefully discern this.

-Scoring Range: Assign an integer score between 1 to 10

** Output format ** 
(Remove symbols that interfere with JSON parsing, don't use " inside reason)
Return the results in the following JSON format, Only output the following JSON format and nothing else:
```json
{{
    "score": an integer score between 1 to 10,
    "reason": "Specific and detailed justification for the score using text elements."
}}
```

** Criteria **
```{criteria}```

** Query **
```{query}```

** Response **
```{response}```

Provide your evaluation based on the criteria restated below:

```{criteria}```

** Output format ** 
(Remove symbols that interfere with JSON parsing, don't use " inside reason)
Return the results in the following JSON format, Only output the following JSON format and nothing else:
```json
{{
    "score": an integer score between 1 to 10,
    "reason": "Specific and detailed justification for the score using text elements."
}}
```"""

# ---------------------------------------------------------------------------
# Evaluation Logic
# ---------------------------------------------------------------------------

def evaluate_writingbench_response(client: OpenAI, model: str, query: str, response: str, checklist: list) -> dict:
    total_score = 0.0
    reasonings = {}
    
    for c in checklist:
        criteria_str = json.dumps(c, ensure_ascii=False)
        user_prompt = WRITINGBENCH_EVALUATE_PROMPT.format(query=query, response=response, criteria=criteria_str)
        try:
            api_response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": WRITINGBENCH_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.2,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            content = api_response.choices[0].message.content
            content = content.replace("```json", "").replace("```", "").strip()
            result = json.loads(content)
            
            score = float(result.get("score", 0))
            reason = result.get("reason", "")
            
            score = max(1.0, min(10.0, score))
            total_score += score
            reasonings[c.get("name", "Unknown")] = reason
            
        except Exception as e:
            print(f"[WARN] API call failed for WritingBench criterion: {e}", file=sys.stderr)
            reasonings[c.get("name", "Unknown")] = f"Failed: {str(e)}"
            
    avg_score = (total_score / len(checklist)) if checklist else 0.0
    return {"score": avg_score, "reasoning": str(reasonings)}

def evaluate_single_response(client: OpenAI, model: str, query: str, response: str, system_prompt: str) -> dict:
    """Calls the LLM API to score a single response."""
    user_prompt = USER_PROMPT_TEMPLATE.format(query=query, response=response)
    
    try:
        api_response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.2, # Low temperature for consistent judging
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        
        content = api_response.choices[0].message.content
        result = json.loads(content)
        
        # Validation
        scores = result.get("scores", {})
        if scores and isinstance(scores, dict):
            valid_scores = [float(v) for v in scores.values() if isinstance(v, (int, float))]
            if valid_scores:
                score = sum(valid_scores) / len(valid_scores)
            else:
                score = 0
        else:
            print(f"[WARN] Score missing or wrong format in API response. Defaulting to 0. Response content: {content}", file=sys.stderr)
            score = 0
            
        reasoning = str(result.get("analysis", "Parse error or missing analysis."))
        
        # Clamp score between 1 and 10
        score = max(1.0, min(10.0, score))
        
        return {"score": score, "reasoning": reasoning}
        
    except Exception as e:
        print(f"[WARN] API call failed: {e}", file=sys.stderr)
        return {"score": 0, "reasoning": f"Error: {str(e)}"}

# ---------------------------------------------------------------------------
# JSONL Processing
# ---------------------------------------------------------------------------

def process_file(
    input_path: str,
    output_path: str,
    client: OpenAI,
    model: str,
    dataset: str,
    max_workers: int,
    num_gens: int = 1,
    num_samples: int | None = None,
) -> None:
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [l.strip() for l in in_path.read_text("utf-8").splitlines() if l.strip()]
    print(f"Scoring Practical Ingenuity for {len(lines)} instances on dataset '{dataset}' using '{model}'...")

    instances = [json.loads(line) for line in lines]
    if num_samples is not None:
        instances = instances[:num_samples]
        print(f"Evaluating subset: first {len(instances)} samples.")
    
    # 1. Pre-allocate results structure and flatten tasks
    results = [inst.copy() for inst in instances]
    flat_tasks = [] # (instance_idx, response_idx, query, response)
    
    for i, inst in enumerate(results):
        query = inst.get("query", "")
        responses = inst.get("responses", [])
        
        mock_scores = []
        mock_reasons = []
        
        # Only evaluate up to num_gens responses
        for r_idx, resp in enumerate(responses[:num_gens]):
            if not resp or not resp.strip():
                mock_scores.append(0)
                mock_reasons.append("Empty response.")
            else:
                mock_scores.append(-1) # Placeholder
                mock_reasons.append("") # Placeholder
                flat_tasks.append((i, r_idx, query, resp))
        # If there are more responses than num_gens, ignore them in scoring
        inst["practical_ingenuity_scores"] = mock_scores
        inst["practical_ingenuity_reasons"] = mock_reasons

    print(f"Flattened {len(flat_tasks)} evaluation tasks to run with max_workers={max_workers}...")

    # 2. Execute all tasks flatly to maximize worker utilization
    with out_path.open("w", encoding="utf-8") as fout:
        if flat_tasks:
            system_prompt = PROMPT_TEMPLATES.get(dataset, PROMPT_TEMPLATES["LiveIdea"])
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_task = {}
                for task in flat_tasks:
                    i, r_idx, query, resp = task
                    if dataset == "WritingBench":
                        checklist = instances[i].get("checklist", [])
                        future_to_task[executor.submit(evaluate_writingbench_response, client, model, query, resp, checklist)] = task
                    else:
                        future_to_task[executor.submit(evaluate_single_response, client, model, query, resp, system_prompt)] = task
                
                completed = 0
                for future in concurrent.futures.as_completed(future_to_task):
                    task = future_to_task[future]
                    i, r_idx, _, _ = task
                    try:
                        res = future.result()
                        results[i]["practical_ingenuity_scores"][r_idx] = res["score"]
                        results[i]["practical_ingenuity_reasons"][r_idx] = res["reasoning"]
                    except Exception as e:
                        print(f"[ERROR] Task failed: {e}", file=sys.stderr)
                        results[i]["practical_ingenuity_scores"][r_idx] = 0
                        results[i]["practical_ingenuity_reasons"][r_idx] = f"Failed: {e}"
                    
                    completed += 1
                    if completed % 50 == 0 or completed == len(flat_tasks):
                        print(f"  ... {completed}/{len(flat_tasks)} tasks done", file=sys.stderr)

        # 3. Write results in correct order
        for res in results:
            fout.write(json.dumps(res, ensure_ascii=False) + "\n")

    print(f"Done. Results written to '{output_path}'.")

def main() -> None:

    parser = argparse.ArgumentParser(description="Compute Practical Ingenuity using LLM-as-a-Judge.")
    parser.add_argument("--input", required=True, help="Input JSONL file path.")
    parser.add_argument("--output", required=True, help="Output JSONL file path.")
    parser.add_argument("--dataset", required=True, help="Dataset name to select the correct prompt.")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""), help="OpenAI API Key.")
    parser.add_argument("--base-url", default=None, help="Custom Base URL (e.g., for vLLM or OpenAI proxies).")
    parser.add_argument("--model", default="gpt-5.4", help="Model name (default: gpt-5.4).")
    parser.add_argument("--max-workers", type=int, default=20, help="Number of concurrent API requests (default: 20).")
    parser.add_argument("--num-gens", type=int, default=1, help="Number of first responses to evaluate per instance (default: 1).")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of samples to evaluate (default: all samples).",
    )

    args = parser.parse_args()

    if not args.api_key:
        print("[ERROR] API Key is missing. Provide --api-key or set OPENAI_API_KEY environment variable.", file=sys.stderr)
        sys.exit(1)

    if args.num_samples is not None and args.num_samples <= 0:
        print("[ERROR] --num-samples must be a positive integer.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(
        api_key=args.api_key,
        base_url=args.base_url
    )

    process_file(
        input_path=args.input,
        output_path=args.output,
        client=client,
        model=args.model,
        dataset=args.dataset,
        max_workers=args.max_workers,
        num_gens=args.num_gens,
        num_samples=args.num_samples,
    )

if __name__ == "__main__":
    main()