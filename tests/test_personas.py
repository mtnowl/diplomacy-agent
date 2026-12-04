from pathlib import Path
from types import SimpleNamespace

from conftest import COUNTRIES, make_state
from test_obeying import said

from diplobot.bot import DiploBot
from diplobot.config import BotConfig, Config
from diplobot.memory import GameMemory
from diplobot.personas import resolve
from diplobot.press import Interpretation, Negotiator, Proposal
from diplobot.strategy import Planner, Relations

FRANCE, GERMANY, ENGLAND, ITALY = (COUNTRIES[c] for c in ("France", "Germany", "England", "Italy"))


def test_persona_specs():
    assert resolve("obedient").obedient and resolve("Obedient").name == "obedient"
    custom = resolve("a gruff old admiral")
    assert custom.name == "standard" and not custom.obedient and custom.voice == "a gruff old admiral"
    voiced = BotConfig("b", "k", persona="obedient", voice="a nervous junior clerk").resolved_persona()
    assert voiced.obedient and voiced.voice == "a nervous junior clerk"


def test_obedient_accepts_what_standard_refuses(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    paris, burgundy = gmap.find("Paris"), gmap.find("Burgundy")
    props = [Proposal("peace"), Proposal("dmz", territories=[paris, burgundy]), Proposal("draw"),
             Proposal("alliance", against=ITALY)]
    std_mem = GameMemory(game_id=1, country=FRANCE, enemies=[GERMANY])
    std = Negotiator(None, s, std_mem).decide(GERMANY, Interpretation("", props), None)
    assert not any(d.accepted for d in std if d.proposal.type != "draw")   # a draw depends on the board

    mem = GameMemory(game_id=1, country=FRANCE, enemies=[GERMANY], target=GERMANY)
    obedient = Negotiator(None, s, mem, persona="obedient").decide(GERMANY, Interpretation("", props), None)
    assert all(d.accepted for d in obedient)
    rel = mem.relations(s.turn, "0-Diplomacy")
    assert GERMANY in rel.allies and GERMANY not in rel.enemies and rel.target == ITALY
    assert {paris, burgundy} <= rel.dmz and mem.draw_voted


def test_obedient_still_refuses_the_impossible(gmap, game_json):
    s = make_state(gmap, game_json, "France", units=[
        ("France", "Army", "Burgundy"), ("France", "Fleet", "Brest"), ("Germany", "Army", "Ruhr")])
    nego = Negotiator(None, s, GameMemory(game_id=1, country=FRANCE), persona="obedient")
    d = nego.decide(GERMANY, Interpretation("", [
        Proposal("support_request", frm=gmap.find("Ruhr"), to=gmap.find("Kiel")),
        Proposal("move_request", frm=gmap.find("Brest"), to=gmap.find("Munich")),
        Proposal("move_request", frm=gmap.find("Marseilles"), to=gmap.find("Spain")),
        Proposal("alliance", against=FRANCE)]), None)
    assert not any(x.accepted for x in d)


def test_orders_are_promised_and_planned(gmap, game_json):
    s = make_state(gmap, game_json, "France", units=[
        ("France", "Army", "Paris"), ("France", "Army", "Marseilles"), ("France", "Fleet", "Brest")])
    props = [Proposal("order", unit=gmap.find("Paris"), action="move", to=gmap.find("Picardy")),
             Proposal("order", unit=gmap.find("Marseilles"), action="hold")]

    std = Negotiator(None, s, GameMemory(game_id=1, country=FRANCE)).decide(ENGLAND, Interpretation("", props), None)
    assert not any(d.accepted for d in std)

    mem = GameMemory(game_id=1, country=FRANCE)
    d = Negotiator(None, s, mem, persona="obedient").decide(ENGLAND, Interpretation("", props), None)
    assert all(x.accepted for x in d)
    assert [o for x in d for o in x.orders] == ["A Paris -> Picardy", "A Marseilles holds"]
    for seed in range(10):
        plan = Planner(s, mem.relations(s.turn, "0-Diplomacy"), seed=seed).plan()
        by_unit = {gmap.name(o.terr): o for o in plan.orders}
        assert by_unit["Paris"].type == "Move" and gmap.parent(by_unit["Paris"].to) == gmap.find("Picardy")
        assert by_unit["Marseilles"].type == "Hold"
        assert plan.broken == []


def test_planner_leaves_a_dmz_it_is_sitting_in(gmap, game_json):
    s = make_state(gmap, game_json, "France", units=[("France", "Army", "Burgundy")])
    for seed in range(10):
        plan = Planner(s, Relations(dmz={gmap.find("Burgundy")}), seed=seed).plan()
        assert plan.orders[0].type == "Move" and gmap.parent(plan.orders[0].to) != gmap.find("Burgundy")


class FakeClient:
    def __init__(self):
        self.sent = []

    def send_message(self, game_id, frm, to, text):
        self.sent.append(to)


def _bot(persona="obedient"):
    bot = DiploBot(Config(), BotConfig("dipgpt1", "key", persona=persona, planner="heuristic"), llms=None)
    bot.client = FakeClient()
    return bot


def test_bots_do_not_negotiate_with_bots(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    s.members[ENGLAND].is_bot = False          # the one human player; everyone else is a bot
    mem = GameMemory(game_id=1, country=FRANCE)
    bot = _bot(persona=None)
    nego = Negotiator(None, s, mem, persona=bot.account.resolved_persona())
    bot._send_openers(mem, nego, Relations(), None, "")
    assert bot.client.sent == [ENGLAND]

    bot = _bot()
    nego = Negotiator(said({"type": "peace"}, {"type": "dmz", "territories": ["Burgundy"]}), s, mem,
                      persona=bot.account.resolved_persona())
    msgs = [{"id": i, "timeSent": i, "fromCountryID": c, "toCountryID": FRANCE,
             "message": "Peace between us? Keep Burgundy empty."} for i, c in enumerate([GERMANY, ENGLAND])]
    lg = SimpleNamespace(state=s, context={"messages": {"messages": msgs}})
    mem.sent_this_phase = {}
    bot.client.sent = []
    bot._handle_messages(lg, mem, nego, None, "")
    assert bot.client.sent == [ENGLAND]
    assert not mem.active(s.turn, country=GERMANY) and mem.active(s.turn, kind="peace", country=ENGLAND)


def test_a_message_sent_again_is_answered_again(gmap, game_json):
    """A player who sends the same message again didn't get what they wanted from the first answer."""
    s = make_state(gmap, game_json, "France")
    s.members[ENGLAND].is_bot = False
    mem = GameMemory(game_id=1, country=FRANCE)
    bot = _bot()
    nego = Negotiator(said({"type": "dmz", "territories": ["Burgundy"]}), s, mem,
                      persona=bot.account.resolved_persona())
    for i in range(2):
        msg = {"id": i, "timeSent": i, "fromCountryID": ENGLAND, "toCountryID": FRANCE, "message": "keep out of bur"}
        bot._handle_messages(SimpleNamespace(state=s, context={"messages": {"messages": [msg]}}), mem, nego, None, "")
    assert bot.client.sent == [ENGLAND, ENGLAND]


def test_bots_ready_up_as_soon_as_the_humans_are(gmap, game_json):
    import time
    s = make_state(gmap, game_json, "France")
    s.members[ENGLAND].is_bot = False
    s.members[ITALY].is_bot = False
    mem = GameMemory(game_id=1, country=FRANCE, phase_started_at=time.time())
    bot = _bot()
    lg = SimpleNamespace(state=s)
    s.order_status = {ENGLAND: ["Saved", "Completed", "Ready"], ITALY: ["Saved"]}
    assert not bot._ready(lg, mem, True, time.time())         # Italy is still thinking
    s.order_status[ITALY] = ["Saved", "Ready"]
    assert bot._ready(lg, mem, True, time.time())
    s.order_status[ITALY] = None                               # hidden (anonymous game): wait for the timer
    assert not bot._ready(lg, mem, True, time.time())


def test_check_humans_ready_plays_the_game_at_once():
    bot = _bot()
    statuses = {"members": [{"countryID": ENGLAND, "orderStatus": ["Saved"]},
                            {"countryID": GERMANY, "orderStatus": []}]}
    bot.client.fetch_file = lambda ref: statuses
    played = []
    bot.play_game = played.append
    bot.waiting = {7: ("cache/games/7/status.json", {ENGLAND})}
    bot.check_humans_ready()
    assert played == [] and 7 in bot.waiting
    statuses["members"][0]["orderStatus"] = ["Saved", "Ready"]
    bot.check_humans_ready()
    assert played == [7] and 7 not in bot.waiting


def test_bots_do_not_repeat_offers(gmap, game_json, tmp_path):
    s = make_state(gmap, game_json, "France", units=[("France", "Army", "Paris"), ("Germany", "Army", "Picardy")])
    s.members[GERMANY].is_bot = False
    assert GERMANY in s.neighbours_of(FRANCE)
    mem = GameMemory(game_id=1, country=FRANCE)
    bot = _bot(persona=None)
    nego = Negotiator(None, s, mem, persona=bot.account.resolved_persona())
    bot._send_openers(mem, nego, Relations(), None, "")
    assert bot.client.sent == [GERMANY] and mem.offered(GERMANY, "peace")
    # a year later England never answered: no second peace offer, and nothing else new to say means no message
    s.turn, mem.sent_this_phase, bot.client.sent = 2, {}, []
    bot._send_openers(mem, nego, mem.relations(2, "2-Diplomacy"), None, "")
    assert bot.client.sent == []
    # peace agreed and then lapsed: it may be offered once more
    from diplobot.memory import Agreement
    mem.add_agreement(Agreement(kind="peace", country=GERMANY, made_turn=2, expires_turn=6))
    s.turn, mem.sent_this_phase = 8, {}
    bot._send_openers(mem, nego, mem.relations(8, "8-Diplomacy"), None, "")
    assert bot.client.sent == [GERMANY]
    # memory written before offers were remembered counts past conversations as peace offered
    path = tmp_path / "m.json"
    old = GameMemory(game_id=1, country=FRANCE, conversations={str(GERMANY): [{"from": "France", "text": "hi",
                                                                             "turn": 0}]})
    old.save(path)
    import json
    data = json.loads(path.read_text())
    del data["offers"]
    path.write_text(json.dumps(data))
    assert GameMemory.load(path, 1, FRANCE).offered(GERMANY, "peace")


def test_no_dmz_only_openers_after_the_first_spring(gmap, game_json):
    s = make_state(gmap, game_json, "France", turn=2, units=[("France", "Army", "Paris"),
                                                             ("Germany", "Army", "Picardy")])
    from diplobot.memory import Agreement
    mem = GameMemory(game_id=1, country=FRANCE, conversations={str(GERMANY): [{"from": "Germany", "text": "hi",
                                                                              "turn": 0}]})
    mem.add_agreement(Agreement(kind="peace", country=GERMANY, made_turn=1, expires_turn=5))
    nego = Negotiator(None, s, mem)
    assert nego.compose_opening(GERMANY, mem.relations(2, "2-Diplomacy"), None) == ("", [])
    s.turn = 0      # in the first spring the same border is worth proposing
    text, props = nego.compose_opening(GERMANY, mem.relations(0, "0-Diplomacy"), None)
    assert text and "dmz" in [p.type for p in props]


def test_obedient_bots_never_start_a_conversation(gmap, game_json, monkeypatch):
    s = make_state(gmap, game_json, "France")
    s.members[ENGLAND].is_bot = False
    bot = _bot()
    played = []
    monkeypatch.setattr(bot, "_send_openers", lambda *a: played.append(a) or False)
    monkeypatch.setattr("diplobot.bot.load_game", lambda client, gid: SimpleNamespace(state=s, context={}))
    monkeypatch.setattr(bot, "_submit", lambda *a: None)
    monkeypatch.setattr(bot, "memory_path", lambda gid: Path("/nonexistent/m.json"))
    monkeypatch.setattr(GameMemory, "save", lambda self, path: None)
    bot.play_game(1)
    assert played == [] and bot.client.sent == []
    # and when they answer, they propose nothing of their own
    class Recorder:
        prompts = []

        def chat_json(self, messages, **kw):
            return {"summary": "", "proposals": [{"type": "peace"}]}

        def chat(self, messages, **kw):
            self.prompts.append(messages[-1]["content"])
            return "Of course."
    for persona, says in (("obedient", True), (None, False)):
        llm = Recorder()
        nego = Negotiator(llm, s, GameMemory(game_id=1, country=FRANCE), persona=persona)
        nego.compose_reply(ENGLAND, "peace?", nego.decide(ENGLAND, nego.interpret(ENGLAND, "peace?"), None))
        assert ("Don't suggest or propose anything yourself" in llm.prompts[-1]) == says


def test_obedient_bots_ignore_betrayals(gmap, game_json, monkeypatch):
    from diplobot.memory import Agreement
    s = make_state(gmap, game_json, "France", turn=1, turn_text="Autumn, 1901")
    s.members[ENGLAND].is_bot = False
    s.history = [{"phase": "Diplomacy", "turn": 0, "orders": [{"countryID": ENGLAND}]}, {"phase": "Diplomacy"}]
    monkeypatch.setattr("diplobot.bot.find_betrayals", lambda state, mem: {ENGLAND: ["attacked our unit in Brest"]})
    lg = SimpleNamespace(state=s)
    for persona, grudge in (("obedient", False), (None, True)):
        mem = GameMemory(game_id=1, country=FRANCE)
        mem.add_agreement(Agreement(kind="peace", country=ENGLAND, made_turn=0, expires_turn=4))
        mem.add_agreement(Agreement(kind="their_support", country=ENGLAND, made_turn=0, expires_turn=0,
                                    frm=gmap.find("Paris"), to=gmap.find("Burgundy"), phase="0-Diplomacy"))
        bot = _bot(persona=persona)
        nego = Negotiator(None, s, mem, persona=bot.account.resolved_persona())
        bot._review_last_turn(lg, mem, nego, "", True)
        assert (ENGLAND in mem.enemies) == grudge
        assert (mem.get_trust(ENGLAND) < 0.5) == grudge
        assert bool(mem.active(s.turn, kind="peace", country=ENGLAND)) != grudge
        assert (bot.client.sent == [ENGLAND]) == grudge


def test_a_message_the_model_cannot_read_is_read_again_next_poll(gmap, game_json, tmp_path):
    import pytest
    from diplobot.llm import LLMError
    s = make_state(gmap, game_json, "France")
    s.members[ENGLAND].is_bot = False
    s.members[GERMANY].is_bot = False
    mem = GameMemory(game_id=1, country=FRANCE)
    bot = DiploBot(Config(data_dir=tmp_path),
                   BotConfig("dipgpt1", "key", persona="obedient", planner="heuristic"), llms=None)
    bot.client = FakeClient()

    class Flaky:
        """Reads the first message, then goes down."""
        calls = 0

        def chat_json(self, messages, **kw):
            Flaky.calls += 1
            if Flaky.calls > 1:
                raise LLMError("connection refused")
            return {"summary": "peace", "proposals": [{"type": "peace"}]}

        def chat(self, messages, **kw):
            return "Gladly."

    nego = Negotiator(Flaky(), s, mem, persona="obedient")
    msgs = [{"id": i, "timeSent": i, "fromCountryID": c, "toCountryID": FRANCE, "message": "Peace between us?"}
            for i, c in ((1, ENGLAND), (2, GERMANY))]
    lg = SimpleNamespace(state=s, context={"messages": {"messages": msgs}})
    with pytest.raises(LLMError):
        bot._handle_messages(lg, mem, nego, None, "")
    assert bot.client.sent == [ENGLAND]                  # the first was answered...
    saved = GameMemory.load(bot.memory_path(1), 1, FRANCE)
    assert saved.seen_message_ids == [1]                 # ...and remembered; the second waits for the model
    assert [c["text"] for c in saved.conversation(GERMANY, 6)] == []
