from methods.mad_base import MAD

class CW_Regenerate(MAD):
    def __init__(self, general_config, method_config_name=None):
        method_config_name = "config_main" if method_config_name is None else method_config_name
        super().__init__(general_config, method_config_name)

        self.num_generations = self.method_config.get("num_generations", 5)
    
    def inference(self, sample):
        prompt, multimodal_content = self.prepare_sample_content(sample)
        responses = self.call_llm_creativity(
            prompt=prompt,
            multimodal_content=multimodal_content,
            num_generations=self.num_generations
        )

        return {"responses": responses, "num_generations": self.num_generations}
