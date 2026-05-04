"""
azure_openai_client.py — Azure OpenAI wrapper with the same interface as
gemini_client.GeminiClient. Drop-in replacement: notebook 02 changes by 5 lines.

Requires four pieces of Azure config (your admin / portal will have them):
    api_key         the Azure OpenAI resource key
    azure_endpoint  e.g. "https://my-resource.openai.azure.com/"
    api_version     e.g. "2024-08-01-preview"  (whatever your team uses)
    deployment      the *deployment name* set up in Azure
                    — NOT the model name. e.g. "gpt-4o-mini-prod"

Usage:
    from azure_openai_client import AzureOpenAIClient
    client = AzureOpenAIClient(
        api_key=...,
        azure_endpoint=...,
        api_version="2024-08-01-preview",
        deployment="gpt-4o-mini",
        cache_path="/content/drive/MyDrive/PAG-Capstone/cache/cache_azure.jsonl",
        rpm=60,
    )
    text = client.generate("hello")
    psp  = client.generate("...", json_mode=True)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Deque

# pip install openai
from openai import AzureOpenAI
from openai import (
    APIStatusError,
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
)


class _RateLimiter:
    """Sliding-window rate limiter pinned to N requests per 60 seconds."""

    def __init__(self, rpm: int):
        self.rpm = rpm
        self._timestamps: Deque[float] = deque()

    def acquire(self) -> None:
        now = time.time()
        while self._timestamps and now - self._timestamps[0] > 60:
            self._timestamps.popleft()
        if len(self._timestamps) >= self.rpm:
            sleep_for = 60 - (now - self._timestamps[0]) + 0.1
            if sleep_for > 0:
                time.sleep(sleep_for)
            now = time.time()
            while self._timestamps and now - self._timestamps[0] > 60:
                self._timestamps.popleft()
        self._timestamps.append(time.time())


class AzureOpenAIClient:
    """Drop-in replacement for GeminiClient. Same .generate(...) signature."""

    def __init__(
        self,
        api_key: str,
        azure_endpoint: str,
        api_version: str,
        deployment: str,
        cache_path: str | os.PathLike = "cache.jsonl",
        rpm: int = 60,
        max_retries: int = 6,
        system_message: str = "You are a helpful assistant.",
    ):
        self.client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
        )
        self.deployment = deployment
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.rate_limiter = _RateLimiter(rpm)
        self.max_retries = max_retries
        self.system_message = system_message
        self._cache: dict[str, str] = {}
        self._load_cache()

    # ── caching ─────────────────────────────────────────────────────────────

    @staticmethod
    def _hash_key(prompt: str, deployment: str, json_mode: bool, temperature: float) -> str:
        h = hashlib.sha256()
        h.update(b"azure:")
        h.update(deployment.encode())
        h.update(b"|")
        h.update(str(json_mode).encode())
        h.update(b"|")
        h.update(f"{temperature:.4f}".encode())
        h.update(b"|")
        h.update(prompt.encode("utf-8"))
        return h.hexdigest()

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        with open(self.cache_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec["completion"]
                except Exception:
                    continue
        print(f"[azure-openai] loaded {len(self._cache)} cached completions from {self.cache_path}")

    def _append_cache(self, key: str, completion: str) -> None:
        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "completion": completion}) + "\n")
        self._cache[key] = completion

    # ── public API ──────────────────────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        json_mode: bool = False,
        temperature: float = 0.6,
        max_output_tokens: int = 2048,
    ) -> str:
        """Same interface as GeminiClient.generate. Returns the model's text."""
        key = self._hash_key(prompt, self.deployment, json_mode, temperature)
        if key in self._cache:
            return self._cache[key]

        kwargs = {
            "model": self.deployment,  # Azure uses *deployment name*, not model name
            "messages": [
                {"role": "system", "content": self.system_message},
                {"role": "user", "content": prompt},
            ],
            "max_completion_tokens": max_output_tokens,
        }
        # gpt-5 family on Azure only supports temperature=1.0 (the default).
        # We only attach temperature explicitly when caller asked for non-default,
        # so default-value calls work on the new models.
        if abs(temperature - 1.0) > 1e-9:
            kwargs["temperature"] = temperature
        if json_mode:
            # OpenAI's JSON mode. The prompt must mention JSON for this to work
            # — our PSP_BUILDER prompt already says "Return ONLY valid JSON."
            kwargs["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            self.rate_limiter.acquire()
            try:
                resp = self.client.chat.completions.create(**kwargs)
                text = resp.choices[0].message.content or ""
                self._append_cache(key, text)
                return text
            except (RateLimitError, APITimeoutError, APIConnectionError) as e:
                last_err = e
                if attempt == self.max_retries - 1:
                    raise
                sleep = min(60, (2 ** attempt) + 1)
                print(
                    f"[azure-openai] retryable error ({type(e).__name__}); "
                    f"sleeping {sleep}s then retry {attempt + 2}/{self.max_retries}"
                )
                time.sleep(sleep)
            except APIStatusError as e:
                last_err = e
                if e.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    sleep = min(60, (2 ** attempt) + 1)
                    print(
                        f"[azure-openai] {e.status_code}; "
                        f"sleeping {sleep}s then retry {attempt + 2}/{self.max_retries}"
                    )
                    time.sleep(sleep)
                else:
                    raise
        raise RuntimeError(f"unreachable: exhausted retries; last error: {last_err}")
