from methods.mad_base import MAD
import concurrent.futures
import re

class CW_SoM(MAD):
    """
    Society of Mind (SoM) Framework for Creativity Settings.
    
    Architecture (Equivalent to MAD with num_rounds = 0):
    - Runs `num_generations` (N) INDEPENDENT sessions to ensure fair set-level evaluation.
    - Inside each session:
        1. Propose: `num_agents` independently generate initial drafts in parallel.
           (NO interaction or debate between agents).
        2. Judge/Consensus: The LLM API acts as a Meta-Agent (Judge). Instead of regurgitating text,
           it outputs the winning Agent's ID. Python extracts the exact corresponding draft.
    """

    _INITIAL_PROMPT = (
        "{query}"
    )

    _JUDGE_PROMPT = (
        "Task: {query}\n\n"
        "Several independent experts have submitted their answers below:\n"
        "{all_answers}\n"
        "As an impartial and expert judge, evaluate these answers based on their creativity, "
        "logical coherence, and alignment with the task. Select the single best answer.\n\n"
        "IMPORTANT: You must output ONLY the Agent Number of the winning answer enclosed in <winner> tags. "
        "For example, if Agent 2 is the best, output exactly:\n"
        "<winner>2</winner>\n\n"
        "Do NOT output the text of the answer itself, and do NOT provide any reasoning or extra text."
    )

    def __init__(self, general_config, method_config_name=None):
        method_config_name = "config_main" if method_config_name is None else method_config_name
        super().__init__(general_config, method_config_name)

        self.num_generations = self.method_config.get("num_generations", 5)
        self.num_agents = self.method_config.get("num_agents", 4)

    def _format_all_answers(self, answers: list) -> str:
        """Formats all parallel answers for the Judge prompt to use exact Agent IDs."""
        parts = []
        for i, ans in enumerate(answers):
            parts.append(f"--- Agent {i + 1} ---\n{ans}")
        return "\n\n".join(parts)

    def _run_single_som_session(self, query: str, multimodal_content) -> str:
        """Executes a complete isolated SoM session yielding exactly one final answer."""
        
        # Phase 1: Blind Parallel Generation (num_rounds = 0)
        initial_prompt = self._INITIAL_PROMPT.format(query=query)
        answers = self.call_llm_creativity(
            prompt=initial_prompt,
            multimodal_content=multimodal_content,
            num_generations=self.num_agents
        )

        # Phase 2: Immediate Final Consensus / Judge Selection via Index Extraction
        judge_prompt = self._JUDGE_PROMPT.format(
            query=query,
            all_answers=self._format_all_answers(answers)
        )
        
        judge_raw_output = self.call_llm_creativity(
            prompt=judge_prompt,
            multimodal_content=multimodal_content,
            num_generations=1
        )[0]

        # Extract the winning index using Regex
        winning_index = 0 # Default fallback to Agent 1
        match = re.search(r"<winner>\s*(\d+)\s*</winner>", judge_raw_output, re.IGNORECASE)
        
        if match:
            try:
                # Convert 1-based Agent ID to 0-based list index
                extracted_id = int(match.group(1)) - 1
                # Validate the index is within bounds
                if 0 <= extracted_id < len(answers):
                    winning_index = extracted_id
            except ValueError:
                print("Error to extract final voting. Fallback to select the result of the 1st agent!")
                pass # Stick to default if casting fails

        return answers[winning_index]

    def inference(self, sample):
        prompt, multimodal_content = self.prepare_sample_content(sample)
        query = sample["query"]

        final_responses = [None] * self.num_generations

        # Execute N independent generation sessions to match baselines fairly
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_generations) as executor:
            # Map futures to their original index to maintain order
            futures = {
                executor.submit(self._run_single_som_session, query, multimodal_content): i 
                for i in range(self.num_generations)
            }
            
            for future in concurrent.futures.as_completed(futures):
                idx = futures[future]
                final_responses[idx] = future.result()

        return {
            "responses": final_responses,
            "num_generations": self.num_generations,
            "num_agents_per_run": self.num_agents,
            "num_rounds": 0, # Explicitly stating 0 rounds for logging/metrics
        }