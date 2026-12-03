from methods.mad_base import MAD
import concurrent.futures

class CW_SelfRefine(MAD):
    """
    Self-Refine Framework (Simplified Single-Step Refinement).
    
    Architecture:
    - Runs `num_generations` (N) INDEPENDENT sessions to ensure fair evaluation.
    - Inside each session:
        1. Initial Draft: The LLM generates a basic baseline answer.
        2. Iterative Refinement: Over `num_refinement_steps`, the LLM is given its 
           previous draft and asked to improve it directly in a single step 
           (bypassing the separate critique generation to serve as a standard baseline).
    """

    _INITIAL_PROMPT = (
        "{query}"
    )

    _REFINE_PROMPT = (
        "Your task:\n{query}\n\n"
        "Your previous draft:\n---\n{draft}\n---\n\n"
        "Based on the task, write an improved and better version of your previous draft. "
        "Address any weaknesses and provide a higher-quality answer. "
        "Provide only your full updated answer."
        "{len_constraints}"
    )

    def __init__(self, general_config, method_config_name=None):
        method_config_name = "config_main" if method_config_name is None else method_config_name
        super().__init__(general_config, method_config_name)

        self.num_generations = self.method_config.get("num_generations", 5)
        self.num_refinement_steps = self.method_config.get("num_refinement_steps", 2)

    def _run_single_chain(self, query: str, multimodal_content) -> str:
        """Runs one independent self-refine chain and returns the final refined output."""
        len_constraints = ""
        if "Write in approximately" in query:
            len_constraints = " Your final answer MUST adhere to the specified length constraints mentioned in the given task."
        
        # Step 1: Generate initial draft
        initial_prompt = self._INITIAL_PROMPT.format(query=query)
        draft = self.call_llm_creativity(
            prompt=initial_prompt, 
            multimodal_content=multimodal_content, 
            num_generations=1
        )[0]

        # Step 2: Iteratively refine the draft
        for _ in range(self.num_refinement_steps):
            refine_prompt = self._REFINE_PROMPT.format(
                query=query, 
                draft=draft,
                len_constraints=len_constraints
            )
            # Override the draft with the newly improved version
            draft = self.call_llm_creativity(
                prompt=refine_prompt, 
                multimodal_content=multimodal_content, 
                num_generations=1
            )[0]

        return draft

    def inference(self, sample):
        prompt, multimodal_content = self.prepare_sample_content(sample)
        query = sample["query"]

        final_responses = [None] * self.num_generations

        # Execute N independent generation sessions in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_generations) as executor:
            # Map futures to their original index to maintain order
            futures = {
                executor.submit(self._run_single_chain, query, multimodal_content): i 
                for i in range(self.num_generations)
            }
            
            for future in concurrent.futures.as_completed(futures):
                idx = futures[future]
                final_responses[idx] = future.result()

        return {
            "responses": final_responses,
            "num_generations": self.num_generations,
            "num_refinement_steps": self.num_refinement_steps,
        }