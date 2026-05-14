"""Flan-T5-family backend (seq2seq). Point `T5_MODEL_ID` to your fine-tuned checkpoint."""

from __future__ import annotations

import os

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from services.prompts import story_prompt_t5

_bundle: tuple[AutoTokenizer, AutoModelForSeq2SeqLM, torch.device] | None = None


def _device() -> torch.device:
    dev = int(os.getenv("GENERATION_DEVICE", "-1"))
    if dev >= 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{dev}")
    return torch.device("cpu")


def _lazy_load() -> tuple[AutoTokenizer, AutoModelForSeq2SeqLM, torch.device]:
    global _bundle  # noqa: PLW0603
    if _bundle is None:
        mid = (os.getenv("T5_MODEL_ID") or "google/flan-t5-small").strip()
        device = _device()
        tokenizer = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForSeq2SeqLM.from_pretrained(mid)
        model.to(device)
        model.eval()
        _bundle = (tokenizer, model, device)
    return _bundle


@torch.inference_mode()
def generate(user_story: str) -> str:
    tokenizer, model, device = _lazy_load()
    text = story_prompt_t5(user_story)
    max_in = getattr(tokenizer, "model_max_length", 512) or 512
    max_in = min(max_in, 2048)
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_in)
    encoded = {k: v.to(device) for k, v in encoded.items()}
    max_new = int(os.getenv("MAX_NEW_TOKENS_T5", "768"))
    gen_kw: dict = {
        "max_new_tokens": max_new,
        "num_beams": int(os.getenv("T5_NUM_BEAMS", "4")),
        "do_sample": False,
        "early_stopping": True,
    }
    ngram = int(os.getenv("T5_NO_REPEAT_NGRAM", "4"))
    if ngram > 0:
        gen_kw["no_repeat_ngram_size"] = ngram
    out = model.generate(**encoded, **gen_kw)
    return tokenizer.decode(out[0], skip_special_tokens=True).strip()
