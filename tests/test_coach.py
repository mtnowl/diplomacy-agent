from types import SimpleNamespace

from conftest import COUNTRIES, make_state

from diplobot.bot import DiploBot
from diplobot.coach import Coach, _last_turn, _messages, _saved_orders, _say
from diplobot.config import BotConfig, Config
from diplobot.loader import LoadedGame
from diplobot.personas import resolve

ENGLAND, FRANCE, GERMANY = (COUNTRIES[c] for c in ("England", "France", "Germany"))


def _cfg(tmp_path) -> Config:
    cfg = Config(data_dir=tmp_path, planner="heuristic")
    cfg.bots = [BotConfig("dipgpt1", "k1", persona="obedient"), BotConfig("me", "k2", persona="coach")]
    return cfg


def test_a_coach_is_a_persona_that_never_plays(tmp_path):
    assert resolve("coach").coaches and not resolve("obedient").coaches
    cfg = _cfg(tmp_path)
    assert [b.name for b in cfg.players] == ["dipgpt1"] and [b.name for b in cfg.coaches] == ["me"]
    bot = DiploBot(cfg, cfg.coaches[0])
    bot.client = SimpleNamespace(list_games=lambda: (_ for _ in ()).throw(AssertionError("a coach polled")))
    bot.poll_once()     # returns without looking at a game, so it can never order, write or vote


def _game(gmap, game_json, slots, status, messages=(), public=(), history=None):
    s = make_state(gmap, game_json, "England", slots=slots, history=history)
    ctx = {"game": {"name": "test"}, "member": {"countryID": ENGLAND, "orderStatus": status},
           "orders": {"orders": slots}, "messages": {"messages": list(messages)}}
    return LoadedGame(state=s, context=ctx, messages_json={"messages": list(public)})


def test_it_sees_the_orders_the_player_has_saved(gmap, game_json):
    edi, lon, nth, lvp = (gmap.find(t) for t in ("Edinburgh", "London", "North Sea", "Liverpool"))
    slots = [{"type": "Move", "terrID": edi, "toTerrID": nth, "fromTerrID": None, "viaConvoy": False,
              "unitType": "Fleet"},
             {"type": "Support move", "terrID": lon, "toTerrID": nth, "fromTerrID": None, "viaConvoy": False,
              "unitType": "Fleet"},
             {"type": "Hold", "terrID": lvp, "toTerrID": None, "fromTerrID": None, "viaConvoy": False,
              "unitType": "Army"}]
    status, saved = _saved_orders(_game(gmap, game_json, slots, ["Saved"]))
    assert status == "some saved, not yet marked ready"
    s = _game(gmap, game_json, slots, ["Saved"]).state
    assert [_say(s, o, False) for o in saved] == ["F Edinburgh -> North Sea", "F London: no order yet",
                                                  "A Liverpool holds"]
    assert [_say(s, o, True) for o in saved] == ["F Edi -> NTH", "F Lon: no order yet", "A Lvp holds"]
    assert _saved_orders(_game(gmap, game_json, slots, []))[0].startswith("none saved yet")
    assert _saved_orders(_game(gmap, game_json, slots, ["Saved", "Completed", "Ready"]))[0] == "saved and marked ready"


def test_it_sees_messages_and_last_turn(gmap, game_json):
    pic, bre = gmap.find("Picardy"), gmap.find("Brest")
    msgs = [{"id": 2, "turn": 0, "timeSent": 20, "fromCountryID": ENGLAND, "toCountryID": FRANCE,
             "message": "Sure &amp; thanks<br />E"},
            {"id": 1, "turn": 0, "timeSent": 10, "fromCountryID": FRANCE, "toCountryID": ENGLAND,
             "message": "Peace?"}]
    public = [{"id": 9, "turn": 0, "timeSent": 15, "fromCountryID": GERMANY, "toCountryID": 0, "message": "Hi all"}]
    assert _messages(_game(gmap, game_json, [], [], msgs, public)) == [
        "[Spring 1901] France to England: Peace?", "[Spring 1901] Germany to everyone: Hi all",
        "[Spring 1901] England to France: Sure & thanks\nE"]
    history = {"phases": [
        {"turn": 0, "phase": "Diplomacy", "turnText": "Spring, 1901", "orders": [
            {"countryID": FRANCE, "terrID": bre, "unitType": "Fleet", "type": "Move", "toTerrID": pic,
             "fromTerrID": None, "viaConvoy": False, "success": False, "dislodged": False}]},
        {"turn": 1, "phase": "Diplomacy", "turnText": "Autumn, 1901", "orders": []}]}
    s = make_state(gmap, game_json, "England", history=history)
    when, last = _last_turn(s)
    assert when == "Spring, 1901" and [(o.describe(s, True), r) for o, r in last["France"]] == [("F Bre -> Pic", " (failed)")]


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def chat(self, messages, **kw):
        self.prompts.append(messages)
        return "Move F Edinburgh - North Sea."


def test_asking_briefs_the_model_and_remembers_the_conversation(gmap, game_json, tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    edi, nth = gmap.find("Edinburgh"), gmap.find("North Sea")
    slots = [{"type": "Move", "terrID": edi, "toTerrID": nth, "fromTerrID": None, "viaConvoy": False,
              "unitType": "Fleet"}]
    msgs = [{"id": 1, "turn": 0, "timeSent": 10, "fromCountryID": FRANCE, "toCountryID": ENGLAND,
             "message": "Keep out of the Channel and we're friends."}]
    lg = _game(gmap, game_json, slots, ["Saved"], msgs)
    monkeypatch.setattr("diplobot.coach.load_game", lambda client, game_id, **kw: lg)
    llm = FakeLLM()
    coach = Coach(cfg, cfg.coaches[0], llm, None)
    r = coach.ask(lg.state.game_id, "What now? edi-nth?")
    assert r["answer"] == "Move F Edi - NTH."           # written as players write, like the bots' messages
    assert r["view"]["saved"] == ["F Edi -> NTH"]
    system, prompt = llm.prompts[0][0]["content"], llm.prompts[0][1]["content"]
    assert "coaching the person who plays England" in system
    assert "F Edinburgh -> North Sea" in prompt and "Keep out of the Channel" in prompt
    assert "policy network's orders for their units" in prompt and "France:" in prompt   # suggestion, prediction
    assert prompt.endswith("They ask: What now? edi (Edinburgh)-nth (North Sea)?")   # spelt out for the model
    # the planner's suggestion is the bots' own planner, from England's side
    assert r["view"]["suggested"] and r["view"]["predicted"]["France"]
    # remembered in the coach's memory file, and shown to the model next time
    coach.ask(lg.state.game_id, "And then?")
    assert "Coach: Move F Edi (Edinburgh) - NTH (North Sea)." in llm.prompts[1][1]["content"]
    assert [c["from"] for c in coach.forget(lg.state.game_id)["conversation"]] == []
