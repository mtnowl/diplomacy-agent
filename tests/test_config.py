"""Settings in the repository, secrets beside them: layering, the keys file, the committed files themselves."""
from pathlib import Path

import pytest

from diplobot.config import Config, TesterConfig, write_keys

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def clean_env(monkeypatch):
    for k in ("DIPLOBOT_PLANNER", "DIPLOBOT_KEYS_FILE", "DIPLOBOT_LLM_MODEL", "DIPLOBOT_POLICY_URL",
              "DIPLOBOT_SERVER_URL", "DIPLOBOT_LLM_URL", "DIPLOBOT_LLM_API_KEY", "DIPLOBOT_NO_LLM"):
        monkeypatch.delenv(k, raising=False)


def test_layers_merge_tables_and_replace_the_bot_list(tmp_path, clean_env):
    base = tmp_path / "base.toml"
    base.write_text('poll_seconds = 15\n[llm]\nmodel = "big"\ntemperature = 0.7\n'
                    '[[bots]]\nname = "a"\n[[bots]]\nname = "b"\n')
    over = tmp_path / "over.toml"
    over.write_text('poll_seconds = 3\n[llm]\nmodel = "small"\n[[bots]]\nname = "c"\nplanner = "heuristic"\n')
    cfg = Config.load([base, over])
    assert cfg.poll_seconds == 3 and cfg.llm.model == "small" and cfg.llm.temperature == 0.7
    assert [b.name for b in cfg.bots] == ["c"]


def test_keys_come_from_the_keys_file(tmp_path, clean_env, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("diplobot.toml").write_text('[[bots]]\nname = "a"\n[[bots]]\nname = "b"\n[tester]\nname = "t"\n')
    Path("diplobot.local.toml").write_text('poll_seconds = 7\n')
    write_keys(Path("keys.toml"), {"a": "key-a"}, TesterConfig("t", "key-t"))
    cfg = Config.load()
    assert cfg.poll_seconds == 7                                # diplobot.local.toml is read by default
    assert [(b.name, b.api_key) for b in cfg.bots] == [("a", "key-a"), ("b", "")]
    assert cfg.missing_keys() == ["b"]
    assert (cfg.tester.name, cfg.tester.api_key) == ("t", "key-t")
    # more keys later keep the earlier ones, and anything else in the file (an [llm] api_key)
    Path("keys.toml").write_text(Path("keys.toml").read_text() + '\n[llm]\napi_key = "sk-llm"\n')
    write_keys(Path("keys.toml"), {"b": "key-b"})
    cfg = Config.load()
    assert cfg.missing_keys() == [] and cfg.llm.api_key == "sk-llm" and cfg.tester.api_key == "key-t"
    assert Path("keys.toml").stat().st_mode & 0o077 == 0


def test_a_named_file_must_exist(tmp_path, clean_env):
    with pytest.raises(FileNotFoundError):
        Config.load([tmp_path / "nope.toml"])


def test_the_committed_settings_load_and_hold_no_secrets(clean_env, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("DIPLOBOT_KEYS_FILE", "/nonexistent/keys.toml")
    main = Config.load(["diplobot.toml"])
    assert main.planner == "policy" and len(main.players) == 7
    assert all(b.name.startswith("dipgpt") for b in main.players)
    assert [(b.name, b.llm) for b in main.coaches] == [("player", "coach")]
    for f in [ROOT / "diplobot.toml", *sorted((ROOT / "configs").glob("*.toml"))]:
        assert "api_key = \"" not in f.read_text().replace('api_key = ""', ""), f
        assert "oauth_token = \"" not in f.read_text().replace('oauth_token = ""', ""), f
        cfg = Config.load(["diplobot.toml", str(f.relative_to(ROOT))])
        assert cfg.bots and not any(b.api_key for b in cfg.bots)
    compare = Config.load(["diplobot.toml", "configs/compare-planners.toml"])
    assert [b.resolved_planner(compare.planner) for b in compare.bots] == ["policy"] + ["heuristic"] * 6
