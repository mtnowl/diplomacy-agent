"""Configuration, from a TOML file (see config.example.toml) with a few environment overrides."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .personas import Persona, resolve

PLANNERS = ("policy", "heuristic")

DEFAULT_PERSONAS = [
    "a warm, plain-spoken diplomat who values long-term partnerships and keeps their word",
    "a cautious, polite strategist who prefers clear, concrete agreements",
    "a charming, slightly theatrical aristocrat who loves grand alliances",
    "a blunt, practical general who respects strength and dislikes waffle",
    "a friendly, upbeat negotiator who always looks for a win-win deal",
    "a reserved, calculating statesman who speaks briefly and precisely",
    "a proud but fair ruler who is generous to friends and unforgiving to traitors",
]


@dataclass
class LLMConfig:
    enabled: bool = True
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5:7b"
    api_key: str = ""
    temperature: float = 0.7
    timeout: float = 180.0


@dataclass
class PolicyConfig:
    url: str = "http://localhost:8765"   # the policy service (compose publishes it here)
    samples: int = 8               # order sets the network draws per decision
    temperature: float = 0.5
    timeout: float = 10.0
    startup_wait_seconds: int = 60  # how long `run` waits for the service to answer before giving up


@dataclass
class BotConfig:
    name: str
    api_key: str
    persona: str = ""       # a preset name (see personas.py, e.g. "obedient") or a sentence describing the voice
    voice: str = ""         # optional: overrides a preset's default voice
    planner: str = ""       # "policy" or "heuristic"; empty: the config's top-level `planner`

    def resolved_planner(self, default: str) -> str:
        return self.planner or default

    def resolved_persona(self) -> Persona:
        return resolve(self.persona, self.voice or None)


@dataclass
class Config:
    server_url: str = "http://localhost:43000"
    data_dir: Path = Path(".diplobot")
    poll_seconds: float = 15.0
    negotiation_seconds: float = 120.0     # how long to talk before marking orders ready in a movement phase
    ready_check_seconds: float = 2.0       # between polls, how often to check whether the humans are all ready
    max_replies_per_phase: int = 4         # per correspondent, so a bot doesn't flood a player
    max_openers_per_phase: int = 3         # conversations a bot starts in a movement phase
    planner: str = "policy"                # how bots choose orders: "policy" (the network) or "heuristic"
    llm: LLMConfig = field(default_factory=LLMConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    bots: list[BotConfig] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        data: dict = {}
        if path:
            p = Path(path)
            if p.exists():
                data = tomllib.loads(p.read_text())
            else:
                raise FileNotFoundError(f"Config file {p} not found")
        cfg = cls()
        for key in ("server_url", "poll_seconds", "negotiation_seconds", "ready_check_seconds",
                    "max_replies_per_phase", "max_openers_per_phase", "planner"):
            if key in data:
                setattr(cfg, key, type(getattr(cfg, key))(data[key]))
        if "data_dir" in data:
            cfg.data_dir = Path(data["data_dir"])
        llm = data.get("llm", {})
        for key in ("enabled", "base_url", "model", "api_key", "temperature", "timeout"):
            if key in llm:
                setattr(cfg.llm, key, llm[key])
        policy = data.get("policy", {})
        for key in ("url", "samples", "temperature", "timeout", "startup_wait_seconds"):
            if key in policy:
                setattr(cfg.policy, key, type(getattr(cfg.policy, key))(policy[key]))
        for i, b in enumerate(data.get("bots", [])):
            planner = b.get("planner", "")
            if planner not in ("", *PLANNERS):
                raise ValueError(f"bots[{i}].planner must be \"policy\" or \"heuristic\", not {planner!r}")
            cfg.bots.append(BotConfig(name=b.get("name", f"bot{i + 1}"), api_key=b["api_key"],
                                      persona=b.get("persona") or DEFAULT_PERSONAS[i % len(DEFAULT_PERSONAS)],
                                      voice=b.get("voice", ""), planner=planner))
        # environment overrides, handy for one-off runs
        cfg.server_url = os.environ.get("DIPLOBOT_SERVER_URL", cfg.server_url)
        cfg.llm.base_url = os.environ.get("DIPLOBOT_LLM_URL", cfg.llm.base_url)
        cfg.llm.model = os.environ.get("DIPLOBOT_LLM_MODEL", cfg.llm.model)
        cfg.llm.api_key = os.environ.get("DIPLOBOT_LLM_API_KEY", cfg.llm.api_key)
        cfg.policy.url = os.environ.get("DIPLOBOT_POLICY_URL", cfg.policy.url)
        if os.environ.get("DIPLOBOT_NO_LLM"):
            cfg.llm.enabled = False
        cfg.planner = os.environ.get("DIPLOBOT_PLANNER", cfg.planner)
        if cfg.planner not in PLANNERS:
            raise ValueError(f"planner must be \"policy\" or \"heuristic\", not {cfg.planner!r}")
        return cfg
