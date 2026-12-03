import re
from methods.mad_base import MAD

class CW_COT(MAD):
    def __init__(self, general_config, method_config_name=None):
        method_config_name = "config_main" if method_config_name is None else method_config_name
        super().__init__(general_config, method_config_name)

        self.num_generations = self.method_config.get("num_generations", 5)
    
    def _extract_answer(self, text: str) -> str:
        # Try closed tag first
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        # Fallback: from <answer> to end of string (when LLM doesn't close the tag)
        match = re.search(r"<answer>(.*)", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        # Last resort: strip <reason> block entirely
        text, count = re.subn(r"<reason>.*?</reason>", "", text, flags=re.DOTALL | re.IGNORECASE)
        if count == 0:
            print("Warning: No <reason> block found to remove. Using full text as fallback.")
        return text.strip()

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

    def inference(self, sample):
        prompt, multimodal_content = self.prepare_sample_content(sample)

        len_constraints = ""
        if "Write in approximately" in prompt:
            num_words = self.extract_n_words(prompt)
            if num_words is not None:
                len_constraints = f" Your final answer within <answer></answer> tags MUST be approximately {num_words} words long."
            else:
                len_constraints = "Your final answer within <answer></answer> tags MUST adhere to the specified length constraints mentioned in the given task."
        
        cot_prompt = (
            f"{prompt}\n\n"
            "Within <reason></reason> tags, briefly brainstorm highly original ideas (2-3 sentences max). "
            "Then, write your final response within <answer></answer> tags built upon these ideas."
            f"{len_constraints}\n\n"
            "Respond in the following format:\n<reason>\n...\n</reason>\n<answer>\n...\n</answer>"
        )

        raw_responses = self.call_llm_creativity(
            prompt=cot_prompt,
            multimodal_content=multimodal_content,
            num_generations=self.num_generations
        )
        
        responses = [self._extract_answer(r) for r in raw_responses]

        return {"responses": responses, "num_generations": self.num_generations}
