"""Language model clients: one for any OpenAI-compatible chat completions server, one for Claude Code.

The first covers the usual ways of running a model locally: Ollama (http://localhost:11434/v1), llama.cpp's
llama-server, LM Studio, vLLM and LocalAI. Hosted APIs with the same interface work too, given an API key.

The second runs the `claude` command line (Claude Code), so it uses whatever that is logged in with, e.g. a Claude
subscription. Both have the same chat / chat_json / available methods; make_llm picks one from the settings.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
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


class ClaudeCodeLLM:
    """Claude through the `claude` command line in print mode, one process per call.

    It runs with Claude Code's own system prompt replaced by ours, no tools, no settings files (so no hooks or
    plugins), no saved session, and from an empty directory (so no CLAUDE.md). ANTHROPIC_API_KEY is left out of its
    environment, so it never bills an API key: it signs in with `oauth_token` (from `claude setup-token`, e.g. in a
    container, with a configuration directory of its own) or else the way `claude` does interactively (`claude auth
    login`, or CLAUDE_CODE_OAUTH_TOKEN in the environment). Temperature and max_tokens have no equivalent there and
    are ignored; the prompts already ask for short answers.
    """

    def __init__(self, model: str = "haiku", effort: str = "", timeout: float = 180.0, oauth_token: str = "",
                 command: str = "claude"):
        self.model = model
        self.effort = effort
        self.timeout = timeout
        self.oauth_token = oauth_token
        self.command = command
        self.calls = 0
        self.seconds = 0.0
        self._cwd = tempfile.mkdtemp(prefix="diplobot-claude-")

    def _env(self) -> dict:
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        if self.oauth_token:
            env["CLAUDE_CODE_OAUTH_TOKEN"] = self.oauth_token
            env["CLAUDE_CONFIG_DIR"] = os.path.join(self._cwd, ".claude")   # writable, and nobody's settings
        return env

    def _argv(self, system: str) -> list[str]:
        argv = [self.command, "-p", "--output-format", "json", "--model", self.model, "--tools", "",
                "--setting-sources", "", "--no-session-persistence", "--system-prompt", system]
        if self.effort:
            argv += ["--effort", self.effort]
        return argv

    def chat(self, messages: list[dict], json_mode: bool = False, temperature: float | None = None,
             max_tokens: int | None = None) -> str:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        if json_mode:
            system += "\n\nAnswer with a single JSON object and nothing else."
        prompt = render_turns([m for m in messages if m["role"] != "system"])
        last: Exception | None = None
        for attempt in range(2):
            start = time.monotonic()
            try:
                proc = subprocess.run(self._argv(system), input=prompt, capture_output=True, text=True,
                                      timeout=self.timeout, cwd=self._cwd, env=self._env())
                self.calls += 1
                self.seconds += time.monotonic() - start
                try:
                    out = json.loads(proc.stdout)
                except ValueError:
                    raise LLMError(f"claude exited {proc.returncode}: {(proc.stderr or proc.stdout)[:300]}")
                if out.get("is_error") or proc.returncode != 0:
                    raise LLMError(f"claude: {str(out.get('result') or out.get('subtype') or proc.stderr)[:300]}")
                return str(out.get("result") or "").strip()
            except (OSError, subprocess.TimeoutExpired, LLMError) as exc:
                last = exc
                log.warning("Claude Code call failed (attempt %d): %s", attempt + 1, exc)
                time.sleep(1.0)
        raise LLMError(str(last))

    def chat_json(self, messages: list[dict], temperature: float = 0.2, max_tokens: int | None = None) -> dict:
        return parse_json(self.chat(messages, json_mode=True))

    def available(self) -> bool:
        """Whether `claude` is installed and answers: one short call, as `claude auth status` takes any token."""
        if not shutil.which(self.command):
            return False
        try:
            self.chat([{"role": "system", "content": "Answer in one word."},
                       {"role": "user", "content": "Say OK."}])
            return True
        except LLMError:
            return False


def render_turns(messages: list[dict]) -> str:
    """A conversation as one prompt, for a backend that takes a single message: the earlier turns (e.g. worked
    examples) as a transcript, then the last message to answer."""
    if len(messages) == 1:
        return messages[0]["content"]
    earlier = "\n\n".join(f"<{m['role']}>\n{m['content']}\n</{m['role']}>" for m in messages[:-1])
    return (f"The conversation so far:\n\n{earlier}\n\nAnswer this next message the same way, giving only the "
            f"answer:\n\n{messages[-1]['content']}")


def make_llm(settings) -> LLM | ClaudeCodeLLM:
    """The client for one set of model settings (a config.LLMConfig)."""
    if settings.provider == "claude-code":
        return ClaudeCodeLLM(settings.model, settings.effort, settings.timeout, settings.oauth_token)
    return LLM(settings.base_url, settings.model, settings.api_key, settings.temperature, settings.timeout)


def describe(settings) -> str:
    """Which model, and where, for log messages."""
    if settings.provider == "claude-code":
        return f"{settings.model} via Claude Code" + (f" ({settings.effort} effort)" if settings.effort else "")
    return f"{settings.model} at {settings.base_url}"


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
