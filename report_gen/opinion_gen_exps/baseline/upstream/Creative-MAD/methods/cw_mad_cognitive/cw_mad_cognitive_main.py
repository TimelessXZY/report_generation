from methods.mad_base import MAD
import concurrent.futures
import re
import threading
import torch
from sentence_transformers import SentenceTransformer

# Module-level singleton: load the embedding model once per process.
# Cache stores (model, lock) so the lock is shared across all instances
# that use the same model name — preventing concurrent encode() calls.
_EMBED_MODEL_CACHE: dict = {}
_EMBED_MODEL_CACHE_LOCK = threading.Lock()


def _get_embed_model(model_name: str):
    with _EMBED_MODEL_CACHE_LOCK:
        if model_name not in _EMBED_MODEL_CACHE:
            model = SentenceTransformer(model_name, trust_remote_code=True, device="cpu")
            _EMBED_MODEL_CACHE[model_name] = (model, threading.Lock())
        return _EMBED_MODEL_CACHE[model_name]


class CW_MAD_Cognitive(MAD):
    """
    Cognitive-Lens Multi-Agent Debate (Cognitive-MAD) for Creative Tasks.

    Theoretical basis:
      - de Bono (1985) Six Thinking Hats: meaningful cognitive diversity comes from
        assigning distinct THINKING MODES, not just domain roles. A "mathematician"
        may still write like a "historian" when given a creative task; but an agent
        anchored to an "Analytical" processing mode will consistently reason
        differently from one anchored to an "Emotional" or "Critical" mode.
      - Hong & Page (2004): groups with diverse cognitive heuristics outperform
        groups of uniformly high-ability agents on complex problem-solving tasks.
        Cognitive diversity is more reliable than ability diversity alone.
      - Kenett et al. (2014) / Mednick (1962 RAT): creative insight arises from
        connecting semantically distant concepts. EPS filtering maximizes the
        semantic distance of stimuli each agent receives per round.

    Two-layer anti-convergence design:
      1. Cognitive Lens (de Bono 1985 / Hong & Page 2004):
         Each agent is assigned one of five distinct cognitive processing modes
         (Analytical / Emotional / Critical / Analogical / Practical) that persists
         as system_prompt across ALL rounds. The lens determines HOW the agent
         evaluates peer ideas and generates its own response. Critically, the debate
         prompt explicitly reinforces the lens every round — preventing the drift
         toward group consensus that occurs when role-based personas fade during
         synthesis.
      2. EPS Filtering (Kenett et al. 2014):
         The answer pool is embedded once per round; each agent receives only its
         top_k_distant most semantically distant peers as input. This ensures that
         the creative stimulus each agent receives is maximally different from its
         own current direction, amplifying exploration over exploitation.

    Architecture (per session):
      Phase 1 — Propose : num_agents independent initial drafts, each under a
                          distinct cognitive lens as system_prompt. (parallel)
      Phase 2 — Debate  : num_rounds rounds. Pool embedded once per round (thread-
                          safe); each agent sees top_k_distant most distant peers
                          and processes them through its cognitive lens before
                          synthesizing. (parallel per round)
      Phase 3 — Judge   : LLM judge selects winner by agent ID; Python extracts
                          the exact text (no regeneration).

    num_generations independent sessions run in parallel.
    """

    # ------------------------------------------------------------------
    # Cognitive Lenses — deterministic assignment: agent i → _LENSES[i % 5]
    # Based on de Bono (1985) Six Thinking Hats, adapted for open-ended
    # creative tasks. Each entry is (lens_name, system_prompt_description).
    # The lens defines a cognitive PROCESSING MODE, not a domain role.
    # ------------------------------------------------------------------
    _LENSES = [
        (
            "Analytical",
            "You process all information through an analytical and logical lens. "
            "When approaching any task, you identify underlying structures, patterns, and evidence. "
            "You ask: what logic connects the elements, what structure can be revealed, "
            "what reasoning makes this idea compelling and coherent?",
        ),
        (
            "Emotional",
            "You process all information through an emotional and human-centered lens. "
            "When approaching any task, you focus on human impact, feelings, values, and lived experience. "
            "You ask: how does this affect people deeply, what emotions does it evoke, "
            "what human truth or vulnerability does it reveal?",
        ),
        (
            "Critical",
            "You process all information through a critical and adversarial lens. "
            "When approaching any task, you interrogate assumptions, surface hidden contradictions, "
            "and find the perspective that challenges the obvious. "
            "You ask: what is being overlooked, what tension or paradox exists here, "
            "what would a skeptic or contrarian notice?",
        ),
        (
            "Analogical",
            "You process all information through an analogical and cross-domain lens. "
            "When approaching any task, you draw unexpected connections to distant domains, "
            "metaphors, and parallel systems. "
            "You ask: what surprising analogy illuminates this, what can be borrowed from an unrelated field, "
            "what deeper pattern connects seemingly unrelated things?",
        ),
        (
            "Practical",
            "You process all information through a practical and implementation-focused lens. "
            "When approaching any task, you evaluate real-world feasibility, concrete mechanisms, "
            "and actionable outcomes. "
            "You ask: what actually works in practice, how would this be realized step by step, "
            "what real-world constraints and opportunities shape the best solution?",
        ),
    ]

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------
    _INITIAL_PROMPT = "{query}"

    # Debate: EPS-filtered peers + cognitive lens reinforcement.
    # Two key differences from cw_mad_filter:
    #   1. Agent evaluates peers explicitly THROUGH its own cognitive lens
    #      (not neutrally) — preserving its cognitive identity during synthesis.
    #   2. The lens_name is injected into the prompt as an explicit reminder,
    #      anchoring the agent's perspective across every round.
    _DEBATE_PROMPT = (
        "Task: {query}\n\n"
        "The most distinct perspectives from other agents:\n"
        "{peer_answers}\n\n"
        "Your most recent idea:\n"
        "{own_answer}\n\n"
        "Within <critique></critique> tags, evaluate the other perspectives through YOUR {lens_name} lens: "
        "identify which elements resonate with your cognitive mode and why, "
        "filtering out anything that pulls you away from your distinct angle.\n"
        "Then within <answer></answer> tags, use those identified elements as inspiration to write an "
        "improved response that goes BEYOND merely combining them — your response should contain at least "
        "one idea or angle that none of the previous responses explored. "
        "Let your {lens_name} lens shape how you develop and express your answer. "
        "Do NOT reference other agents, the debate process, or include any meta-commentary.{len_constraints}\n\n"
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

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------
    def __init__(self, general_config, method_config_name=None):
        method_config_name = "config_main" if method_config_name is None else method_config_name
        super().__init__(general_config, method_config_name)

        self.num_generations = self.method_config.get("num_generations", 5)
        self.num_agents = self.method_config.get("num_agents", 5)
        self.num_rounds = self.method_config.get("num_rounds", 2)
        self.top_k_distant = self.method_config.get("top_k_distant", 2)
        self.save_debate_result = self.method_config.get("save_debate_result", False)

        embedding_model_name = self.method_config.get(
            "embedding_model_name", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self._embed_model, self._embed_lock = _get_embed_model(embedding_model_name)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _extract_answer(self, text: str) -> str:
        match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        match = re.search(r"<answer>(.*)", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        text, count = re.subn(r"<critique>.*?</critique>", "", text, flags=re.DOTALL | re.IGNORECASE)
        if count == 0:
            print("Warning: No <critique> block found. Using full text as fallback.")
        return text.strip()

    def _format_all_answers(self, answers: list) -> str:
        parts = [f"--- Agent {i + 1} ---\n{ans}" for i, ans in enumerate(answers)]
        return "\n\n".join(parts)

    def _extract_n_words(self, query_text: str) -> int:
        match = re.search(r"approximately\s+(\d+)\s+words", query_text, re.IGNORECASE)
        if match:
            return int(match.group(1))
        print(f"Warning: Could not extract word count from query: {query_text[:50]}...")
        return None

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------
    def _embed_answers(self, answers: list) -> torch.Tensor:
        """Return a normalised (N, D) embedding tensor. Thread-safe via lock."""
        with self._embed_lock:
            return self._embed_model.encode(
                answers, convert_to_tensor=True, normalize_embeddings=True
            )

    def _format_distant_peers(self, agent_idx: int, answers: list, emb: torch.Tensor = None) -> str:
        """Build a peer block based on the selection strategy."""
        if self.method_config.get("selection_strategy") == "random":
            import random

            k = min(self.top_k_distant, len(answers) - 1)
            random_indices = random.sample(
                [i for i in range(len(answers)) if i != agent_idx], k
            )
            parts = [f"Agent {j + 1}:\n{answers[j]}" for j in random_indices]
            return "\n\n".join(parts)

        # Default behavior: select top_k_distant most semantically distant peers
        if self.method_config.get("selection_strategy") == "nearest":
            n = len(answers)
            k = min(self.top_k_distant, n - 1)
            sim_row = torch.mv(emb, emb[agent_idx])
            sims = [(sim_row[j].item(), j) for j in range(n) if j != agent_idx]
            sims.sort(key=lambda x: x[0], reverse=True)  # descending → nearest first
            nearest_indices = [j for _, j in sims[:k]]
            parts = [f"Agent {j + 1}:\n{answers[j]}" for j in nearest_indices]
            return "\n\n".join(parts)

        n = len(answers)
        k = min(self.top_k_distant, n - 1)
        sim_row = torch.mv(emb, emb[agent_idx])
        sims = [(sim_row[j].item(), j) for j in range(n) if j != agent_idx]
        sims.sort(key=lambda x: x[0])  # ascending → most distant first
        distant_indices = [j for _, j in sims[:k]]
        parts = [f"Agent {j + 1}:\n{answers[j]}" for j in distant_indices]
        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # Single session
    # ------------------------------------------------------------------
    def _run_single_mad_session(self, query: str, multimodal_content) -> tuple:
        """
        Executes one full Cognitive-MAD session.

        Returns:
            (final_answer: str, round_snapshots: list | None)
            round_snapshots[0]   = initial proposals
            round_snapshots[k]   = after k-th debate round (k >= 1)
        """
        len_constraints = ""
        if "Write in approximately" in query:
            num_words = self._extract_n_words(query)
            if num_words is not None:
                len_constraints = (
                    f" Your final answer within <answer></answer> tags "
                    f"MUST be approximately {num_words} words long."
                )
            else:
                len_constraints = (
                    " Your final answer within <answer></answer> tags "
                    "MUST adhere to the specified length constraints mentioned in the given task."
                )

        # Deterministic lens assignment: agent i → _LENSES[i % 5].
        # With num_agents=5, each session uses all 5 distinct lenses exactly once.
        lenses = [self._LENSES[i % len(self._LENSES)] for i in range(self.num_agents)]

        # ==================================================================
        # Phase 1 — Initial Proposals
        # Each agent generates independently under its assigned cognitive lens.
        # ==================================================================
        answers = [None] * self.num_agents

        def _initial_agent(i):
            _, lens_desc = lenses[i]
            ans = self.call_llm_creativity(
                prompt=self._INITIAL_PROMPT.format(query=query),
                system_prompt=lens_desc,
                multimodal_content=multimodal_content,
                num_generations=1,
            )[0]
            return i, ans

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_agents) as executor:
            for future in concurrent.futures.as_completed(
                [executor.submit(_initial_agent, i) for i in range(self.num_agents)]
            ):
                idx, ans = future.result()
                answers[idx] = ans

        round_snapshots = [list(answers)] if self.save_debate_result else None

        # ==================================================================
        # Phase 2 — Debate Rounds
        # Pool embedded once per round (thread-safe). Each agent:
        #   - Receives only its top_k_distant most distant peers (EPS filter)
        #   - Processes them through its cognitive lens (explicit reinforcement)
        #   - Produces an improved answer that reflects its lens perspective
        # ==================================================================
        def _debate_agent(i, current_answers, emb):
            lens_name, lens_desc = lenses[i]
            peer_block = self._format_distant_peers(i, current_answers, emb)
            prompt = self._DEBATE_PROMPT.format(
                query=query,
                own_answer=current_answers[i],
                peer_answers=peer_block,
                lens_name=lens_name,
                len_constraints=len_constraints,
            )
            raw = self.call_llm_creativity(
                prompt=prompt,
                system_prompt=lens_desc,
                multimodal_content=multimodal_content,
                num_generations=1,
            )[0]
            return i, self._extract_answer(raw)

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_agents) as executor:
            for _ in range(self.num_rounds):
                emb = self._embed_answers(answers)
                new_answers = [None] * self.num_agents
                futures = [
                    executor.submit(_debate_agent, i, answers, emb)
                    for i in range(self.num_agents)
                ]
                for future in concurrent.futures.as_completed(futures):
                    idx, ans = future.result()
                    new_answers[idx] = ans
                answers = new_answers
                if self.save_debate_result:
                    round_snapshots.append(list(answers))

        # ==================================================================
        # Phase 3 — Judge (no lens; impartial evaluation)
        # ==================================================================
        judge_raw = self.call_llm_creativity(
            prompt=self._JUDGE_PROMPT.format(
                query=query,
                all_answers=self._format_all_answers(answers),
            ),
            multimodal_content=multimodal_content,
            num_generations=1,
            temperature=0.2,
        )[0]

        winning_index = 0
        match = re.search(r"<winner>\s*(\d+)\s*</winner>", judge_raw, re.IGNORECASE)
        if match:
            try:
                extracted_id = int(match.group(1)) - 1
                if 0 <= extracted_id < len(answers):
                    winning_index = extracted_id
            except ValueError:
                print("Error extracting judge winner. Fallback to Agent 1.")

        return answers[winning_index], round_snapshots

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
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
            "top_k_distant": self.top_k_distant,
        }
        if self.save_debate_result:
            # debate_results[gen_idx][round_idx] = list of num_agents answers
            # round_idx=0: initial proposals; round_idx=k: after k-th debate round
            result["debate_results"] = debate_results
        return result
