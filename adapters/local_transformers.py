"""Lazy 4-bit Hugging Face backend intended for a Colab T4 or similar GPU."""

import json
import os
from time import perf_counter

from .nlu import NLUError

_MODEL = None
_TOKENIZER = None
_MODEL_ID = None


def complete(instructions, payload):
    global _MODEL, _TOKENIZER, _MODEL_ID
    model_id = os.getenv("NLU_LOCAL_MODEL", "Qwen/Qwen2.5-3B-Instruct")
    if _MODEL is None or _MODEL_ID != model_id:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:
            raise NLUError("自架模型需要安裝 requirements-local.txt") from exc
        if not torch.cuda.is_available():
            raise NLUError("4-bit 自架模型需要 CUDA GPU；請在 Colab 選擇 T4")
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        try:
            _TOKENIZER = AutoTokenizer.from_pretrained(model_id)
            _MODEL = AutoModelForCausalLM.from_pretrained(
                model_id, quantization_config=quantization, device_map="auto",
                torch_dtype=torch.float16,
            )
            _MODEL.eval()
            _MODEL_ID = model_id
        except Exception as exc:
            _MODEL = _TOKENIZER = _MODEL_ID = None
            raise NLUError("載入自架模型失敗；請確認模型名稱、網路與 GPU 記憶體") from exc

    try:
        torch = __import__("torch")
        messages = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": payload},
        ]
        inputs = _TOKENIZER.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        inputs = {key: value.to(_MODEL.device) for key, value in inputs.items()}
        started = perf_counter()
        with torch.inference_mode():
            output = _MODEL.generate(
                **inputs, max_new_tokens=int(os.getenv("NLU_MAX_NEW_TOKENS", "384")),
                do_sample=False, pad_token_id=_TOKENIZER.eos_token_id,
            )
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        generated = output[0, prompt_tokens:]
        content = _TOKENIZER.decode(generated, skip_special_tokens=True).strip()
        return {"content": content, "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": int(generated.shape[-1]),
            "total_tokens": int(output.shape[-1]),
            "latency_seconds": round(perf_counter() - started, 4),
        }}
    except NLUError:
        raise
    except Exception as exc:
        raise NLUError("自架模型生成操作失敗") from exc
