"""Qwen instruct backend (causal LM). Point `QWEN_MODEL_ID` to your fine-tuned checkpoint."""

from __future__ import annotations

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from services.prompts import story_prompt

_bundle: tuple[AutoTokenizer, AutoModelForCausalLM, torch.device] | None = None


def _device() -> torch.device:
    dev = int(os.getenv("GENERATION_DEVICE", "-1"))
    if dev >= 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{dev}")
    return torch.device("cpu")


def _lazy_load() -> tuple[AutoTokenizer, AutoModelForCausalLM, torch.device]:
    global _bundle  # noqa: PLW0603
    if _bundle is None:
        mid = (os.getenv("QWEN_MODEL_ID") or "Qwen/Qwen2.5-0.5B-Instruct").strip()
        device = _device()
        tokenizer = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            mid,
            torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
            trust_remote_code=True,
        )
        model.to(device)
        model.eval()
        _bundle = (tokenizer, model, device)
    return _bundle


@torch.inference_mode()
def generate(user_story: str) -> str:
    tokenizer, model, device = _lazy_load()
    body = story_prompt(user_story)
    messages = [
        {
            "role": "system",
            "content": (
                "You write QA artifacts in the user's exact tagged format. "
                "If the user pastes multiple user stories, you must cover each with its own "
                "TEST_CASE_START...TEST_CASE_END block before DESCRIPTION_START."
            ),
        },
        {"role": "user", "content": body},
    ]
    templated = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    max_in = min(getattr(tokenizer, "model_max_length", 8192) or 8192, 8192)
    encoded = tokenizer(templated, return_tensors="pt", truncation=True, max_length=max_in)
    encoded = {k: v.to(device) for k, v in encoded.items()}
    input_len = encoded["input_ids"].shape[-1]
    max_new = int(os.getenv("MAX_NEW_TOKENS_QWEN", "2048"))
    out = model.generate(
        **encoded,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    gen_ids = out[0, input_len:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
