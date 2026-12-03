from methods.mad_base import MAD
import concurrent.futures
import random
import re

class CW_MAD_Heto_Persona(MAD):
    """
    Multi-Agent Debate (MAD) Framework for Creativity Settings.
    
    Architecture:
    - Runs `num_generations` (N) INDEPENDENT sessions to ensure fair set-level evaluation.
    - Inside each session:
        1. Propose: `num_agents` independently generate initial drafts.
        2. Debate & Refine: Agents critique each other's drafts and refine their own 
           across `num_rounds`.
        3. Judge/Consensus: The LLM API acts as a Judge. Instead of regurgitating text,
           it outputs the winning Agent's ID. Python extracts the exact corresponding draft.
    """

    _PERSONAS = [
        "You are a super-intelligent AI assistant capable of performing tasks more effectively than humans.",
        "You are a mathematician. You are good at math games, arithmetic calculation, and long-term planning.",
        "You are an economist. You are good at economics, finance, and business. You have experience on understanding charts while interpreting the macroeconomic environment prevailing across world economies.",
        "You are a psychologist. You are good at psychology, sociology, and philosophy. You give people scientific suggestions that will make them feel better.",
        "You are a lawyer. You are good at law, politics, and history.",
        "You are a doctor and come up with creative treatments for illnesses or diseases. You are able to recommend conventional medicines, herbal remedies and other natural alternatives. You also consider the patient’s age, lifestyle and medical history when providing your recommendations.",
        "You are a historian. You research and analyze cultural, economic, political, and social events in the past, collect data from primary sources and use it to develop theories about what happened during various periods of history."
    ]

    _INITIAL_PROMPT = "{query}"

    _DEBATE_PROMPT = (
        "Task: {query}\n\n"
        "These are the recent ideas from other agents:\n"
        "{peer_answers}\n"
        "This was your most recent idea:\n"
        "{own_answer}\n\n"
        "Within <critique></critique> tags, briefly evaluate the other ideas (2-3 sentences max), filtering out clichés and synthesizing their best elements into a stronger concept. "
        "Then within <answer></answer> tags, write an improved and highly original response built directly upon this synthesis."
        "Your answer must NOT reference other agents, the debate process, or include any meta-commentary."
        "Your answer MUST follow the constraints of the given task if there are any."
        "{len_constraints}\n\n"
        "Respond in the following format: <critique>\n...\n</critique>\n<answer>\n...\n</answer>"
    )

    _JUDGE_PROMPT = (
        "Task: {query}\n\n"
        "Several experts have debated and submitted their final refined answers below:\n"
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
        self.num_rounds = self.method_config.get("num_rounds", 2)
        self.save_debate_result = self.method_config.get("save_debate_result", False)

    def _extract_answer(self, text: str) -> str:
        # Try closed tag first
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        # Fallback: from <answer> to end of string (when LLM doesn't close the tag)
        match = re.search(r"<answer>(.*)", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        # Last resort: strip <critique> block entirely
        text, count = re.subn(r"<critique>.*?</critique>", "", text, flags=re.DOTALL | re.IGNORECASE)
        if count == 0:
            print("Warning: No <critique> block found to remove. Using full text as fallback.")
        return text.strip()

    def _format_peer_answers(self, answers: list, exclude_index: int) -> str:
        """Formats the peers' answers for the critique prompt."""
        parts = []
        for i, ans in enumerate(answers):
            if i != exclude_index:
                parts.append(f"Agent {i + 1}:\n{ans}")
        return "\n\n".join(parts)

    def _format_all_answers(self, answers: list) -> str:
        """Formats all final answers for the Judge prompt to use exact Agent IDs."""
        parts = []
        for i, ans in enumerate(answers):
            parts.append(f"--- Agent {i + 1} ---\n{ans}")
        return "\n\n".join(parts)

    def extract_n_words(self, query_text: str) -> int:
        """
        Extracts the word count value from the query string using regex.
        Looking for the pattern: 'Write in approximately {number} words.'
        """
        # Pattern explanation:
        # \d+ : matches one or more digits
        # \s+ : matches one or more whitespace characters
        # (?= words) : positive lookahead to ensure it is followed by the word 'words'
        match = re.search(r"approximately\s+(\d+)\s+words", query_text, re.IGNORECASE)
        
        if match:
            # Convert the captured group to an integer
            return int(match.group(1))
        
        # Return None or a default value if the pattern is not found
        print(f"Warning: Could not extract word count from query: {query_text[:50]}...")
        return None

    def _run_single_mad_session(self, query: str, multimodal_content) -> tuple:
        """Executes a complete isolated debate session yielding exactly one final answer.
        
        Returns:
            tuple: (final_answer: str, round_snapshots: list | None)
                round_snapshots[round_idx] = list of N agent answers at that snapshot.
                round_idx=0 is initial proposals; round_idx=k is after k-th debate round.
                round_snapshots is None when save_debate_result is False.
        """
        len_constraints = ""
        if "Write in approximately" in query:
            num_words = self.extract_n_words(query)
            if num_words is not None:
                len_constraints = f" Your final answer within <answer></answer> tags MUST be approximately {num_words} words long."
            else:
                len_constraints = "Your final answer within <answer></answer> tags MUST adhere to the specified length constraints mentioned in the given task."

        # Phase 1: Initial Proposals
        selected_personas = random.sample(self._PERSONAS, self.num_agents)
        answers = [None] * self.num_agents
        
        def _get_initial_answer(i, persona):
            initial_prompt = self._INITIAL_PROMPT.format(query=query)
            ans = self.call_llm_creativity(
                prompt=initial_prompt,
                system_prompt=persona,
                multimodal_content=multimodal_content,
                num_generations=1
            )[0]
            return i, ans

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_agents) as executor:
            futures = [executor.submit(_get_initial_answer, i, selected_personas[i]) for i in range(self.num_agents)]
            for future in concurrent.futures.as_completed(futures):
                idx, ans = future.result()
                answers[idx] = ans

        round_snapshots = [list(answers)] if self.save_debate_result else None

        def _process_agent(i, current_answers, persona):
            peer_block = self._format_peer_answers(current_answers, exclude_index=i)
            round_prompt = self._DEBATE_PROMPT.format(
                query=query,
                own_answer=current_answers[i],
                peer_answers=peer_block,
                len_constraints=len_constraints
            )
            updated_raw = self.call_llm_creativity(
                prompt=round_prompt,
                system_prompt=persona,
                multimodal_content=multimodal_content,
                num_generations=1
            )[0]
            return i, self._extract_answer(updated_raw)

        # Phase 2: Iterative Debate and Refinement — reuse executor across all rounds
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_agents) as executor:
            for _ in range(self.num_rounds):
                new_answers = [None] * self.num_agents
                futures = [executor.submit(_process_agent, i, answers, selected_personas[i]) for i in range(self.num_agents)]
                for future in concurrent.futures.as_completed(futures):
                    idx, updated_ans = future.result()
                    new_answers[idx] = updated_ans
                answers = new_answers
                if self.save_debate_result:
                    round_snapshots.append(list(answers))

        # Phase 3: Final Consensus / Judge Selection via Index Extraction
        judge_prompt = self._JUDGE_PROMPT.format(
            query=query,
            all_answers=self._format_all_answers(answers)
        )
        
        judge_raw_output = self.call_llm_creativity(
            prompt=judge_prompt,
            multimodal_content=multimodal_content,
            num_generations=1,
            temperature=0.2  # Ensure deterministic judging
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
        
        return answers[winning_index], round_snapshots

    def inference(self, sample):
        prompt, multimodal_content = self.prepare_sample_content(sample)
        query = sample["query"]

        final_responses = [None] * self.num_generations
        debate_results = [None] * self.num_generations if self.save_debate_result else None

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_generations) as executor:
            futures = {
                executor.submit(self._run_single_mad_session, query, multimodal_content): i 
                for i in range(self.num_generations)
            }
            
            for future in concurrent.futures.as_completed(futures):
                idx = futures[future]
                final_answer, round_snapshots = future.result()
                final_responses[idx] = final_answer
                if self.save_debate_result:
                    debate_results[idx] = round_snapshots

        result = {
            "responses": final_responses,
            "num_generations": self.num_generations,
            "num_agents_per_run": self.num_agents,
            "num_rounds": self.num_rounds,
        }
        if self.save_debate_result:
            # debate_results[gen_idx][round_idx] = list of N agent answers
            # round_idx=0: initial proposals; round_idx=k: after k-th debate round
            result["debate_results"] = debate_results
        return result