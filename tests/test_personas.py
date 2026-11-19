from types import SimpleNamespace

from conftest import COUNTRIES, make_state

from diplobot.bot import DiploBot
from diplobot.config import BotConfig, Config
from diplobot.memory import GameMemory
from diplobot.personas import resolve
from diplobot.press import Interpretation, Negotiator, Proposal, regex_interpret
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


def test_move_request_is_parsed_promised_and_planned(gmap, game_json):
    s = make_state(gmap, game_json, "France", units=[
        ("France", "Army", "Paris"), ("France", "Army", "Marseilles"), ("France", "Fleet", "Brest")])
    props = regex_interpret(s, "Please move your army in Paris to Picardy, and hold Marseilles.")
    assert [(p.type, p.frm and gmap.name(p.frm), p.to and gmap.name(p.to)) for p in props] == \
        [("move_request", "Paris", "Picardy")]
    props += regex_interpret(s, "Could you hold Marseilles this turn?")
    assert props[-1].type == "move_request" and props[-1].frm == gmap.find("Marseilles") and props[-1].to is None
    assert regex_interpret(s, "I will move Munich to Burgundy") == []     # not one of our units

    std = Negotiator(None, s, GameMemory(game_id=1, country=FRANCE)).decide(ENGLAND, Interpretation("", props), None)
    assert not any(d.accepted for d in std if d.proposal.type != "draw")   # a draw depends on the board

    mem = GameMemory(game_id=1, country=FRANCE)
    d = Negotiator(None, s, mem, persona="obedient").decide(ENGLAND, Interpretation("", props), None)
    assert all(x.accepted for x in d)
    for seed in range(10):
        plan = Planner(s, mem.relations(s.turn, "0-Diplomacy"), seed=seed).plan()
        by_unit = {gmap.name(o.terr): o for o in plan.orders}
        assert by_unit["Paris"].type == "Move" and gmap.parent(by_unit["Paris"].to) == gmap.find("Picardy")
        assert by_unit["Marseilles"].type == "Hold"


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
    bot = DiploBot(Config(), BotConfig("dipgpt1", "key", persona=persona), llm=None)
    bot.client = FakeClient()
    return bot


def test_bots_do_not_negotiate_with_bots(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    s.members[ENGLAND].is_bot = False          # the one human player; everyone else is a bot
    mem = GameMemory(game_id=1, country=FRANCE)
    bot = _bot()
    nego = Negotiator(None, s, mem, persona=bot.account.resolved_persona())
    bot._send_openers(mem, nego, Relations(), None, "")
    assert bot.client.sent == [ENGLAND]

    msgs = [{"id": i, "timeSent": i, "fromCountryID": c, "toCountryID": FRANCE,
             "message": "Peace between us? Keep Burgundy empty."} for i, c in enumerate([GERMANY, ENGLAND])]
    lg = SimpleNamespace(state=s, context={"messages": {"messages": msgs}})
    mem.sent_this_phase = {}
    bot.client.sent = []
    bot._handle_messages(lg, mem, nego, None, "")
    assert bot.client.sent == [ENGLAND]
    assert not mem.active(s.turn, country=GERMANY) and mem.active(s.turn, kind="peace", country=ENGLAND)
