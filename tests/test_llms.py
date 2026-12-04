"""Models per bot and per country, and the Claude Code backend (against a stand-in `claude`, so no real calls)."""
import json
import os
import stat
from pathlib import Path

import pytest

from diplobot.config import BotConfig, Config
from diplobot.llm import LLM, ClaudeCodeLLM, LLMError, make_llm, render_turns


ENGLAND_SETTINGS = '''
[llm]
model = "qwen2.5:7b"
timeout = 90

[llms.haiku]
provider = "claude-code"
model = "haiku"
effort = "low"

[country_llm]
Eng = "haiku"

[[bots]]
name = "a"
[[bots]]
name = "b"
llm = "haiku"
'''


@pytest.fixture
def clean_env(monkeypatch):
    for k in ("DIPLOBOT_PLANNER", "DIPLOBOT_KEYS_FILE", "DIPLOBOT_LLM_MODEL", "DIPLOBOT_POLICY_URL",
              "DIPLOBOT_SERVER_URL", "DIPLOBOT_LLM_URL", "DIPLOBOT_LLM_API_KEY", "DIPLOBOT_NO_LLM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DIPLOBOT_KEYS_FILE", "/nonexistent/keys.toml")


def load(tmp_path, text) -> Config:
    f = tmp_path / "c.toml"
    f.write_text(text)
    return Config.load([f])


def test_a_country_or_a_bot_can_have_its_own_model(tmp_path, clean_env, gmap):
    cfg = load(tmp_path, ENGLAND_SETTINGS)
    haiku = cfg.llm_settings("haiku")
    assert (haiku.provider, haiku.model, haiku.effort, haiku.timeout) == ("claude-code", "haiku", "low", 90)
    assert cfg.llm_names_in_use() == ["", "haiku"]
    a, b = cfg.bots
    england, france = gmap.country_id("England"), gmap.country_id("France")
    assert cfg.llm_for(a, england, gmap) == "haiku"      # England's, whichever bot plays it
    assert cfg.llm_for(a, france, gmap) == ""            # otherwise [llm]...
    assert cfg.llm_for(b, france, gmap) == "haiku"       # ...or the bot's own
    assert isinstance(make_llm(cfg.llm_settings("")), LLM)
    assert isinstance(make_llm(haiku), ClaudeCodeLLM)


@pytest.mark.parametrize("text, problem", [
    ('[country_llm]\nEngland = "nope"\n', "no [llms.nope]"),
    ('[llms.x]\nprovider = "claude-code"\n[[bots]]\nname = "a"\nllm = "y"\n', "no [llms.y]"),
    ('[llms.x]\nprovider = "claude"\n', "provider"),
    ('[llms.x]\nprovider = "claude-code"\neffort = "lowest"\n', "effort"),
    ('[llms.x]\neffort = "low"\n', "only applies"),
])
def test_mistakes_in_the_model_settings_are_reported(tmp_path, clean_env, text, problem):
    with pytest.raises(ValueError, match=problem.replace("[", r"\[")):
        load(tmp_path, text)


def test_an_unknown_country_is_an_error_not_ignored(tmp_path, clean_env, gmap):
    cfg = load(tmp_path, '[llms.x]\nprovider = "claude-code"\n[country_llm]\nAtlantis = "x"\n[[bots]]\nname = "a"\n')
    assert cfg.llm_settings("x").model == "haiku"        # claude-code's default model, not [llm]'s
    with pytest.raises(ValueError, match="Atlantis"):
        cfg.llm_for(cfg.bots[0], gmap.country_id("France"), gmap)


def test_the_committed_claude_config_loads(clean_env, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parent.parent)
    cfg = Config.load(["diplobot.toml", "configs/claude-england.toml"])
    assert cfg.country_llm == {"England": "haiku"} and cfg.llm_settings("haiku").effort == "low"


def fake_claude(tmp_path, reply: dict) -> Path:
    """A stand-in `claude` that records its arguments, input and environment, and prints `reply`."""
    script = tmp_path / "claude"
    log = tmp_path / "calls.jsonl"
    script.write_text(f'''#!/usr/bin/env python3
import json, os, sys
with open({str(log)!r}, "a") as f:
    f.write(json.dumps({{"argv": sys.argv[1:], "stdin": sys.stdin.read(), "cwd": os.getcwd(),
                        "has_api_key": "ANTHROPIC_API_KEY" in os.environ}}) + "\\n")
print({json.dumps(json.dumps(reply))})
print(json.dumps({{"token": os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"),
                  "config": os.environ.get("CLAUDE_CONFIG_DIR")}}), file=sys.stderr)
''')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_claude_code_runs_without_tools_settings_or_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-be-used")
    script = fake_claude(tmp_path, {"type": "result", "is_error": False, "result": '```json\n{"ok": true}\n```'})
    llm = ClaudeCodeLLM("haiku", "low", command=str(script))
    messages = [{"role": "system", "content": "Read Diplomacy messages."},
                {"role": "user", "content": "example in"}, {"role": "assistant", "content": "example out"},
                {"role": "user", "content": "the real one"}]
    assert llm.chat_json(messages) == {"ok": True}
    call = json.loads((tmp_path / "calls.jsonl").read_text())
    argv = call["argv"]
    assert argv[argv.index("--model") + 1] == "haiku" and argv[argv.index("--effort") + 1] == "low"
    assert argv[argv.index("--tools") + 1] == "" and argv[argv.index("--setting-sources") + 1] == ""
    assert "--no-session-persistence" in argv and argv[0] == "-p"
    assert argv[argv.index("--system-prompt") + 1].startswith("Read Diplomacy messages.")
    assert not call["has_api_key"] and call["cwd"] != os.getcwd()
    assert call["stdin"] == render_turns(messages[1:])
    assert call["stdin"].index("example out") < call["stdin"].index("the real one")


def test_the_token_comes_from_the_keys_file_and_gets_a_config_dir_of_its_own(tmp_path, clean_env, monkeypatch):
    keys = tmp_path / "keys.toml"
    keys.write_text('[llm]\noauth_token = "sk-ant-oat01-test"\n')
    monkeypatch.setenv("DIPLOBOT_KEYS_FILE", str(keys))
    cfg = load(tmp_path, ENGLAND_SETTINGS)
    haiku = cfg.llm_settings("haiku")
    assert haiku.oauth_token == "sk-ant-oat01-test"      # [llms.haiku] starts from [llm], token included
    llm = make_llm(haiku)
    env = llm._env()
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-oat01-test"
    assert env["CLAUDE_CONFIG_DIR"].startswith(llm._cwd)
    assert "CLAUDE_CONFIG_DIR" not in ClaudeCodeLLM("haiku")._env()   # no token: claude's own login and settings


def test_a_claude_code_error_is_an_llm_error(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    script = fake_claude(tmp_path, {"type": "result", "is_error": True, "result": "usage limit reached"})
    with pytest.raises(LLMError, match="usage limit"):
        ClaudeCodeLLM("haiku", command=str(script)).chat([{"role": "user", "content": "hi"}])
