"""Ollama via its native ``/api/generate`` endpoint.

Ollama's OpenAI-compatible ``/v1/completions`` returns no logprobs (verified against
Ollama 0.40.16, qwen3.5:9b), so scoring there always fails. The native endpoint does
return ``top_logprobs`` for the first token when ``logprobs`` is set. ``raw`` skips the chat
template and ``think: false`` stops reasoning models from spending the token on a thinking tag.
"""
from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence

from .openai_compat import ProviderError


class OllamaProvider:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        *,
        api_key: Optional[str] = None,
        top_logprobs: int = 20,
        timeout: float = 30.0,
        concurrency: int = 4,
    ) -> None:
        base = (base_url or "http://localhost:11434").rstrip("/")
        if base.endswith("/v1"):  # accept the OpenAI-style URL users already have set
            base = base[:-3]
        self.url = base + "/api/generate"
        self.model = model
        self.api_key = api_key
        self.top_logprobs = top_logprobs
        self.timeout = timeout
        self.concurrency = max(1, concurrency)

    def _one(self, prompt: str) -> Dict[str, float]:
        body = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "raw": True,
                "stream": False,
                "think": False,
                "logprobs": True,
                "top_logprobs": self.top_logprobs,
                "options": {"num_predict": 1, "temperature": 0},
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                data = json.load(resp)
            return {t["token"]: t["logprob"] for t in data["logprobs"][0]["top_logprobs"]}
        except Exception as exc:  # network, HTTP, or a server that returns no logprobs
            raise ProviderError(f"{self.url}: {exc}") from exc

    def score(self, prompts: Sequence[str]) -> List[Dict[str, float]]:
        if len(prompts) <= 1 or self.concurrency == 1:
            return [self._one(p) for p in prompts]
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(self._one, prompts))
