"""Local Pengpai LoRA v2 writer. Lazy, serialized GPU inference, no remote fallback."""
import json
import os
import re
import threading
import time
from pathlib import Path

INSTRUCTION = '你是澎湃新闻社论编辑。请严格依据下面的无风格结构化写作草稿，在不遗漏、不虚构关键事实的前提下，写成一篇结构完整、论证清晰、语气克制且具有澎湃社论风格的文章；只输出标题和正文。'
FUNCTIONS = {'事件引入', '背景铺垫', '问题分析', '原因归因', '政策解读', '案例举证', '对比分析', '建议倡议', '展望结语'}
MODEL_ROOT = Path(__file__).resolve().parents[2] / 'models'


def validate_draft(draft):
    if not isinstance(draft, dict) or not isinstance(draft.get('topic'), str) or not draft['topic'].strip():
        raise ValueError('结构化草稿缺少 topic')
    sections = draft.get('sections')
    if not isinstance(sections, list) or not 4 <= len(sections) <= 7:
        raise ValueError('结构化草稿须含 4–7 个段落')
    for index, section in enumerate(sections, 1):
        if not isinstance(section, dict) or section.get('id') != index:
            raise ValueError('草稿段落 id 须从 1 连续编号')
        if section.get('function') not in FUNCTIONS or not isinstance(section.get('draft'), str) or not section['draft'].strip():
            raise ValueError('草稿段落功能或内容无效')
    return {'topic': draft['topic'].strip(), 'sections': [dict(id=s['id'], function=s['function'], draft=s['draft'].strip()) for s in sections]}


def build_user_prompt(draft):
    return INSTRUCTION + '\n\n【无风格结构化写作草稿】\n' + json.dumps(validate_draft(draft), ensure_ascii=False, indent=2)


class LocalStyleController:
    def __init__(self):
        self.base_path = Path(os.environ.get('RG_CONTROLLER_BASE_MODEL', str(MODEL_ROOT / 'Qwen2.5-7B-Instruct')))
        self.adapter_path = Path(os.environ.get('RG_CONTROLLER_ADAPTER', str(MODEL_ROOT / 'Qwen2.5-7B-Instruct-pengpai-lora-v2')))
        self.device = os.environ.get('RG_CONTROLLER_DEVICE', 'cuda:0')
        self.max_input_tokens = int(os.environ.get('RG_CONTROLLER_MAX_INPUT_TOKENS', '2048'))
        self.max_new_tokens = int(os.environ.get('RG_CONTROLLER_MAX_NEW_TOKENS', '2048'))
        self.tokenizer = None
        self.model = None
        self._lock = threading.RLock()

    def status(self):
        return {'backend': 'local_lora', 'model': self.adapter_path.name, 'loaded': self.model is not None,
                'weights_present': (self.base_path / 'model.safetensors.index.json').exists() and (self.adapter_path / 'adapter_model.safetensors').exists()}

    def _tokenizer(self):
        if self.tokenizer is None:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.base_path), local_files_only=True)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        return self.tokenizer

    def input_tokens(self, draft):
        with self._lock:
            tokenizer = self._tokenizer()
            return len(tokenizer.apply_chat_template([{'role': 'user', 'content': build_user_prompt(draft)}], add_generation_prompt=True))

    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM
        from peft import PeftModel
        if not torch.cuda.is_available() and self.device.startswith('cuda'):
            raise RuntimeError('文风控制器需要可用 CUDA GPU；请检查 RG_CONTROLLER_DEVICE')
        if not (self.adapter_path / 'adapter_model.safetensors').exists():
            raise FileNotFoundError(f'文风控制器权重不存在：{self.adapter_path}')
        base = AutoModelForCausalLM.from_pretrained(str(self.base_path), local_files_only=True,
            torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation='sdpa')
        model = PeftModel.from_pretrained(base, str(self.adapter_path), local_files_only=True)
        self.model = model.to(self.device).eval()

    def generate(self, draft, progress=None):
        notify = progress or (lambda message: None)
        notify('等待文风控制模型推理资源…')
        with self._lock:
            import torch
            tokenizer = self._tokenizer()
            rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': build_user_prompt(draft)}], tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(rendered, return_tensors='pt', add_special_tokens=False)
            width = encoded['input_ids'].shape[1]
            if width > self.max_input_tokens:
                raise ValueError(f'草稿输入 {width} tokens 超过 {self.max_input_tokens}，拒绝静默截断素材')
            notify('正在加载本地 Qwen2.5-7B + LoRA v2…' if self.model is None else '正在使用 LoRA v2 撰写完整社论…')
            self._load()
            context = getattr(self.model.config, 'max_position_embeddings', 32768)
            if width + self.max_new_tokens > context:
                raise ValueError('输入与输出预算超过模型上下文')
            encoded = encoded.to(self.device)
            started = time.monotonic()
            eos = [tokenizer.eos_token_id]
            im_end = tokenizer.convert_tokens_to_ids('<|im_end|>')
            if isinstance(im_end, int) and im_end >= 0 and im_end not in eos:
                eos.append(im_end)
            try:
                with torch.inference_mode():
                    output = self.model.generate(**encoded, max_new_tokens=self.max_new_tokens, do_sample=False,
                        eos_token_id=eos, pad_token_id=tokenizer.pad_token_id, use_cache=True)
                generated = output[0, width:]
                text = tokenizer.decode(generated, skip_special_tokens=True).strip()
                if not len(generated) or (len(generated) >= self.max_new_tokens and generated[-1].item() not in eos):
                    raise RuntimeError('文风模型输出达到长度上限，文章可能不完整；请增加 RG_CONTROLLER_MAX_NEW_TOKENS')
                lines = [line.strip() for line in text.splitlines() if line.strip()]
                if len(lines) < 2:
                    raise RuntimeError('文风模型没有返回完整标题和正文')
                title = re.sub(r'^#{1,6}\s*', '', lines[0]).strip('* ')
                article = '\n\n'.join(lines[1:])
                if len(re.findall(r'[\u4e00-\u9fff]', article)) < 300:
                    raise RuntimeError('文风模型生成正文不足 300 汉字，未达到完整社论要求')
                return {'title': title, 'article': article, 'final_text': f'# {title}\n\n{article}',
                        'writer': self.adapter_path.name, 'input_tokens': width, 'output_tokens': len(generated),
                        'latency_seconds': round(time.monotonic() - started, 2)}
            finally:
                # Release per-request KV tensors; keep model resident for later jobs.
                encoded = None
                if self.device.startswith('cuda'):
                    torch.cuda.empty_cache()


_controller = None
_controller_lock = threading.Lock()


def get_style_controller():
    global _controller
    with _controller_lock:
        if _controller is None:
            _controller = LocalStyleController()
        return _controller
