"""Configuration: settings in the repository, secrets beside them.

Files, merged in order (later ones win; tables merge key by key, and a `bots` list replaces the one before):

  diplobot.toml         the settings and the bots (names, personas, planners), committed to the repository
  diplobot.local.toml   optional personal changes, not committed
  keys.toml             the secrets, not committed: API keys by account name ([keys]), the [tester]'s key, an
                        [llm] api_key; `diplobot local setup` writes it

`-c FILE` (repeatable) replaces the first two, e.g. `-c diplobot.toml -c configs/compare-planners.toml` to play
with a variation kept in configs/. The keys file is `keys_file` in the settings (default keys.toml), or
DIPLOBOT_KEYS_FILE. A few environment variables override settings for one-off runs (see `load`).
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .personas import Persona, resolve

PLANNERS = ("policy", "heuristic")
DEFAULT_FILES = ("diplobot.toml", "diplobot.local.toml")
DEFAULT_KEYS_FILE = "keys.toml"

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
    api_key: str = ""       # usually from keys.toml's [keys]
    persona: str = ""       # a preset name (see personas.py, e.g. "obedient") or a sentence describing the voice
    voice: str = ""         # optional: overrides a preset's default voice
    planner: str = ""       # "policy" or "heuristic"; empty: the config's top-level `planner`

    def resolved_planner(self, default: str) -> str:
        return self.planner or default

    def resolved_persona(self) -> Persona:
        return resolve(self.persona, self.voice or None)


@dataclass
class TesterConfig:
    """A non-bot account for talking to the bots from the command line (`diplobot say`)."""
    __test__ = False        # not a pytest test class, despite the name
    name: str = ""
    api_key: str = ""


@dataclass
class Config:
    server_url: str = "http://localhost:43000"
    data_dir: Path = Path(".diplobot")
    poll_seconds: float = 15.0
    negotiation_seconds: float = 120.0     # how long to talk before marking orders ready in a movement phase
    ready_check_seconds: float = 2.0       # between polls, how often to check whether the humans are all ready
    max_replies_per_phase: int = 4         # per correspondent, so a bot doesn't flood a player
    max_openers_per_phase: int = 3         # conversations a bot starts in a movement phase
    parallel_bots: int = 4                 # bots working on a game at once (the model server's parallel requests)
    planner: str = "policy"                # how bots choose orders: "policy" (the network) or "heuristic"
    keys_file: Path = Path(DEFAULT_KEYS_FILE)
    llm: LLMConfig = field(default_factory=LLMConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    bots: list[BotConfig] = field(default_factory=list)
    tester: TesterConfig = field(default_factory=TesterConfig)
    files: list[Path] = field(default_factory=list)   # what was read, for messages

    @classmethod
    def load(cls, paths: str | Path | list | tuple | None = None) -> "Config":
        """Read the settings files (DEFAULT_FILES when none are given; a missing diplobot.local.toml is fine, a
        missing named file isn't), then the keys file, then the environment."""
        if paths is None or paths == [] or paths == ():
            files = [Path(DEFAULT_FILES[0])] + [Path(p) for p in DEFAULT_FILES[1:] if Path(p).exists()]
        else:
            files = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
        data: dict = {}
        for p in files:
            if not p.exists():
                raise FileNotFoundError(f"Config file {p} not found")
            _merge(data, tomllib.loads(p.read_text()))
        keys_file = Path(os.environ.get("DIPLOBOT_KEYS_FILE") or data.get("keys_file") or DEFAULT_KEYS_FILE)
        keys: dict = {}
        if keys_file.exists():
            secrets = tomllib.loads(keys_file.read_text())
            keys = secrets.pop("keys", {})
            _merge(data, secrets)

        cfg = cls(files=files, keys_file=keys_file)
        for key in ("server_url", "poll_seconds", "negotiation_seconds", "ready_check_seconds",
                    "max_replies_per_phase", "max_openers_per_phase", "parallel_bots", "planner"):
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
            name = b.get("name", f"bot{i + 1}")
            cfg.bots.append(BotConfig(name=name, api_key=b.get("api_key") or keys.get(name, ""),
                                      persona=b.get("persona") or DEFAULT_PERSONAS[i % len(DEFAULT_PERSONAS)],
                                      voice=b.get("voice", ""), planner=planner))
        t = data.get("tester", {})
        cfg.tester = TesterConfig(name=t.get("name", ""), api_key=t.get("api_key") or keys.get(t.get("name", ""), ""))
        # environment overrides, handy for one-off runs (an empty value changes nothing)
        env = {k: v for k, v in os.environ.items() if v}
        cfg.server_url = env.get("DIPLOBOT_SERVER_URL", cfg.server_url)
        cfg.llm.base_url = env.get("DIPLOBOT_LLM_URL", cfg.llm.base_url)
        cfg.llm.model = env.get("DIPLOBOT_LLM_MODEL", cfg.llm.model)
        cfg.llm.api_key = env.get("DIPLOBOT_LLM_API_KEY", cfg.llm.api_key)
        cfg.policy.url = env.get("DIPLOBOT_POLICY_URL", cfg.policy.url)
        if env.get("DIPLOBOT_NO_LLM"):
            cfg.llm.enabled = False
        cfg.planner = env.get("DIPLOBOT_PLANNER", cfg.planner)
        if cfg.planner not in PLANNERS:
            raise ValueError(f"planner must be \"policy\" or \"heuristic\", not {cfg.planner!r}")
        return cfg

    def missing_keys(self) -> list[str]:
        return [b.name for b in self.bots if not b.api_key]


def _merge(into: dict, more: dict) -> None:
    """Merge one TOML document into another: tables key by key, anything else (including lists) replaced."""
    for k, v in more.items():
        if isinstance(v, dict) and isinstance(into.get(k), dict):
            _merge(into[k], v)
        else:
            into[k] = v


def write_keys(path: Path, bot_keys: dict[str, str], tester: TesterConfig | None = None) -> None:
    """Add these API keys to the keys file, keeping whatever else it holds (other accounts, an [llm] api_key)."""
    existing = tomllib.loads(path.read_text()) if path.exists() else {}
    keys = dict(existing.pop("keys", {}))
    keys.update(bot_keys)
    if tester and tester.name:
        existing["tester"] = {"name": tester.name, "api_key": tester.api_key}

    def s(v) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return repr(v)
        return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'

    lines = ["# diplobot's secrets: API keys by account name, written by `diplobot local setup`. Not committed.",
             "[keys]"] + [f"{name} = {s(key)}" for name, key in sorted(keys.items())]
    for table, values in existing.items():
        if isinstance(values, dict):
            lines += ["", f"[{table}]"] + [f"{k} = {s(v)}" for k, v in values.items() if not isinstance(v, dict)]
    path.write_text("\n".join(lines) + "\n")
    try:
        path.chmod(0o600)
    except OSError:
        pass
