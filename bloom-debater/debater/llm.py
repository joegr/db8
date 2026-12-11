"""BLOOM through Ollama's raw completion API.

cmarkea/bloomz-*-sft-chat expects  </s>{user turn}<s>  and writes the reply. Raw mode
keeps Ollama from wrapping the prompt in a template of its own.
"""
from __future__ import annotations
import json
from typing import Iterator
import httpx
from . import config


class LLMError(RuntimeError):
    pass


def bloom_prompt(instruction: str) -> str:
    return f"</s>{instruction.strip()}<s>"


def _options(max_tokens, temperature, seed):
    return {"num_predict": max_tokens, "temperature": temperature, "top_p": 0.9,
            "repeat_penalty": 1.15, "num_ctx": 2048, "seed": seed}


def generate(instruction: str, max_tokens: int = 300, temperature: float = 0.7, seed: int = 0,
             model: str | None = None, raw_prompt: str | None = None, timeout: float = 300) -> str:
    body = {"model": model or config.BLOOM_MODEL, "raw": True, "stream": False,
            "prompt": raw_prompt if raw_prompt is not None else bloom_prompt(instruction),
            "options": _options(max_tokens, temperature, seed), "keep_alive": "30m"}
    try:
        r = httpx.post(f"{config.OLLAMA_URL}/api/generate", json=body, timeout=timeout)
    except httpx.HTTPError as e:
        raise LLMError(f"Ollama is not reachable at {config.OLLAMA_URL}: {e}") from e
    data = r.json()
    if r.status_code != 200 or "error" in data:
        raise LLMError(data.get("error", r.text))
    return data["response"].strip()


def stream(instruction: str, max_tokens: int = 300, temperature: float = 0.7, seed: int = 0) -> Iterator[str]:
    body = {"model": config.BLOOM_MODEL, "raw": True, "stream": True, "prompt": bloom_prompt(instruction),
            "options": _options(max_tokens, temperature, seed), "keep_alive": "30m"}
    with httpx.stream("POST", f"{config.OLLAMA_URL}/api/generate", json=body, timeout=300) as r:
        for line in r.iter_lines():
            if line:
                d = json.loads(line)
                if "error" in d:
                    raise LLMError(d["error"])
                yield d.get("response", "")


def chat(model: str, prompt: str, max_tokens: int = 400) -> str:
    """Plain chat call, used only by the evaluation judge."""
    body = {"model": model, "stream": False, "think": False, "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": 4096}, "keep_alive": "30m"}
    r = httpx.post(f"{config.OLLAMA_URL}/api/chat", json=body, timeout=300)
    data = r.json()
    if "error" in data:
        raise LLMError(data["error"])
    return data["message"]["content"].strip()
