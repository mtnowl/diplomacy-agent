"""A minimal client for any OpenAI-compatible chat completions server.

That covers the usual ways of running a model locally: Ollama (http://localhost:11434/v1), llama.cpp's
llama-server, LM Studio, vLLM and LocalAI. Hosted APIs with the same interface work too, given an API key.
"""
from __future__ import annotations

import json
import logging
import re
import time

import requests

log = logging.getLogger(__name__)


class LLMError(Exception):
    pass


class LLM:
    def __init__(self, base_url: str = "http://localhost:11434/v1", model: str = "qwen2.5:7b",
                 api_key: str = "", temperature: float = 0.7, timeout: float = 180.0, max_tokens: int = 400):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.session = requests.Session()
        if api_key:
            self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.calls = 0
        self.seconds = 0.0

    def chat(self, messages: list[dict], json_mode: bool = False, temperature: float | None = None,
             max_tokens: int | None = None) -> str:
        body: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        last: Exception | None = None
        for attempt in range(2):
            start = time.monotonic()
            try:
                resp = self.session.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout)
                self.calls += 1
                self.seconds += time.monotonic() - start
                if resp.status_code != 200:
                    raise LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                content = resp.json()["choices"][0]["message"]["content"] or ""
                # reasoning models may wrap their thinking in <think> tags
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
                return content
            except (requests.RequestException, KeyError, ValueError, LLMError) as exc:
                last = exc
                log.warning("LLM call failed (attempt %d): %s", attempt + 1, exc)
                time.sleep(1.0)
        raise LLMError(str(last))

    def chat_json(self, messages: list[dict], temperature: float = 0.2, max_tokens: int | None = None) -> dict:
        text = self.chat(messages, json_mode=True, temperature=temperature, max_tokens=max_tokens)
        return parse_json(text)

    def available(self) -> bool:
        try:
            resp = self.session.get(f"{self.base_url}/models", timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False


def parse_json(text: str) -> dict:
    """Parse a JSON object from model output, tolerating code fences and chatter around it."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except ValueError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            value = json.loads(text[start:end + 1])
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
    raise LLMError(f"Not a JSON object: {text[:200]}")
