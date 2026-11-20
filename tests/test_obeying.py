"""The obedient persona carrying out what a player tells it, using the commands that went wrong in a real game."""
from conftest import COUNTRIES, make_state

from diplobot.memory import GameMemory
from diplobot.press import Negotiator, parse_orders
from diplobot.strategy import Planner, PromisedOrder, Relations

RUSSIA = COUNTRIES["Russia"]


class FakeLLM:
    """Answers the extraction call with a fixed reading, and records every prompt."""

    def __init__(self, reading=None, reply="Happy to help."):
        self.reading = reading or {"summary": "", "proposals": []}
        self.reply = reply
        self.prompts = []

    def chat_json(self, messages, **kw):
        self.prompts.append(messages[-1]["content"])
        return self.reading

    def chat(self, messages, **kw):
        self.prompts.append(messages[-1]["content"])
        return self.reply


def described(gmap, props):
    n = lambda t: gmap.name(t) if t else None   # noqa: E731
    return [(p.type, p.action, n(p.unit), n(p.frm), n(p.to)) for p in props]


def obey(s, text, llm=None, mem=None, sender=RUSSIA):
    """Read, decide and plan as the bot does; returns (decisions, by-unit orders over a few seeds, memory)."""
    mem = mem or GameMemory(game_id=1, country=s.me)
    mem.add_message(sender, s.map.country_name(sender), text, s.turn)
    nego = Negotiator(llm, s, mem, persona="obedient")
    decisions = nego.decide(sender, nego.interpret(sender, text), None)
    plans = [Planner(s, mem.relations(s.turn, f"{s.turn}-{s.phase}"), seed=seed).plan() for seed in range(12)]
    assert all(p.broken == [] for p in plans), plans[0].broken
    return decisions, [{s.map.name(o.terr): o.describe(s) for o in p.orders} for p in plans], mem


def test_compact_orders_are_read_exactly(gmap, game_json):
    s = make_state(gmap, game_json, "Italy", units=[
        ("Italy", "Army", "Rumania"), ("Italy", "Fleet", "Greece"), ("Italy", "Fleet", "Aegean Sea"),
        ("Italy", "Fleet", "Naples"), ("Italy", "Army", "Rome"), ("Italy", "Army", "Trieste"),
        ("Austria", "Fleet", "Black Sea"), ("Russia", "Army", "Warsaw")])
    assert described(gmap, parse_orders(s, "move rum-ser, gre-alb, aeg-ion, nap-tys, rom-tus")) == [
        ("order", "move", "Rumania", None, "Serbia"), ("order", "move", "Greece", None, "Albania"),
        ("order", "move", "Aegean Sea", None, "Ionian Sea"), ("order", "move", "Naples", None, "Tyrrhenian Sea"),
        ("order", "move", "Rome", None, "Tuscany")]
    assert described(gmap, parse_orders(s, "A Rum - Ser, F Nap -> Tys")) == [
        ("order", "move", "Rumania", None, "Serbia"), ("order", "move", "Naples", None, "Tyrrhenian Sea")]
    assert described(gmap, parse_orders(s, "hold rum and tri")) == [
        ("order", "hold", "Rumania", None, None), ("order", "hold", "Trieste", None, None)]
    # not requests for our units
    for text in ("I'll move war-ukr", "don't move rum-ser", "keep rum-ser empty", "thanks, sounds good",
                 "hold bla", "war with Austria, thanks bud"):
        assert parse_orders(s, text) == [], text


def test_move_out_of_denmark_is_not_a_hold(gmap, game_json):
    """S1902: "move out of denmark" became "F Denmark holds", and the correction was ignored."""
    s = make_state(gmap, game_json, "Germany", turn=2, turn_text="Spring, 1902", units=[
        ("Germany", "Fleet", "Denmark"), ("Germany", "Army", "Kiel"), ("Germany", "Army", "Munich")])
    # what the model made of it in the real game: a hold
    misread = FakeLLM({"summary": "", "proposals": [{"type": "move_request", "from": "Denmark"}]})
    d, plans, mem = obey(s, "move out of denmark", misread)
    assert d[0].accepted and d[0].proposal.action == "leave"
    assert all(p["Denmark"].startswith("F Denmark -> ") for p in plans)
    # a hold promised earlier is replaced by the correction
    d, plans, _ = obey(s, "hold den", None, mem)
    assert all(p["Denmark"] == "F Denmark holds" for p in plans)
    d, plans, _ = obey(s, "I said move out of denmark, not keep your fleet there", misread, mem)
    assert all(p["Denmark"].startswith("F Denmark -> ") for p in plans)


def test_convoys_do_not_override_promised_moves(gmap, game_json):
    """F1905: England agreed to North Sea -> Norwegian Sea and Skagerrack -> North Sea, then used both fleets to
    convoy Holland -> Sweden."""
    s = make_state(gmap, game_json, "England", turn=9, turn_text="Autumn, 1905", units=[
        ("England", "Fleet", "North Sea"), ("England", "Fleet", "Skagerrack"), ("England", "Army", "Holland"),
        ("England", "Fleet", "Edinburgh")], owners={t: "England" for t in (
            "Holland", "Belgium", "London", "Edinburgh", "Liverpool", "Norway", "Denmark", "Kiel", "Berlin", "Munich",
            "Ruhr", "Brest", "Paris", "Picardy", "Burgundy")})
    # left to itself, England convoys Holland to Sweden or Norway, taking the fleets it was asked to move
    unpromised = [Planner(s, Relations(), seed=seed).plan() for seed in range(12)]
    assert all(any(o.type == "Convoy" for o in p.orders) for p in unpromised)
    d, plans, _ = obey(s, "move nth-nwg and ska-nth")
    assert [o for x in d for o in x.orders] == ["F North Sea -> Norwegian Sea", "F Skagerrack -> North Sea"]
    for p in plans:
        assert p["North Sea"] == "F North Sea -> Norwegian Sea" and p["Skagerrack"] == "F Skagerrack -> North Sea"


def test_bare_move_pairs_are_moves_not_dmzs(gmap, game_json):
    """F1906: "swe-fin and nwy-nth" was read as two demilitarised zones (and as accepting our own DMZ offer)."""
    s = make_state(gmap, game_json, "England", turn=11, turn_text="Autumn, 1906", units=[
        ("England", "Army", "Sweden"), ("England", "Fleet", "Norway"), ("England", "Fleet", "Denmark")])
    mem = GameMemory(game_id=1, country=s.me, pending={str(RUSSIA): {
        "turn": 11, "text": "Shall we keep Finland empty?", "proposals": [{"type": "dmz", "territories": [
            gmap.find("Finland")], "against": None}]}})
    misread = FakeLLM({"summary": "", "answer_to_our_proposal": "accept", "proposals": [
        {"type": "dmz", "territories": ["Sweden", "Finland"]}, {"type": "dmz", "territories": ["Norway", "North Sea"]}]})
    nego = Negotiator(misread, s, mem, persona="obedient")
    interp = nego.interpret(RUSSIA, "swe-fin and nwy-nth")
    assert interp.answer_to_ours == "none" and nego.settle_pending(RUSSIA, interp) == []
    assert described(gmap, interp.proposals) == [("order", "move", "Sweden", None, "Finland"),
                                                ("order", "move", "Norway", None, "North Sea")]
    d, plans, _ = obey(s, "swe-fin and nwy-nth", misread)
    for p in plans:
        assert p["Sweden"] == "A Sweden -> Finland" and p["Norway"] == "F Norway -> North Sea"


def test_supporting_our_own_unit(gmap, game_json):
    """F1905: "support rum-bud with tri" was refused ("no foreign unit to support"), and the second wording was taken
    as Russia offering a support."""
    s = make_state(gmap, game_json, "Italy", turn=9, turn_text="Autumn, 1905", units=[
        ("Italy", "Army", "Rumania"), ("Italy", "Army", "Trieste"), ("Italy", "Army", "Venice"),
        ("Austria", "Army", "Budapest"), ("Austria", "Army", "Vienna")])
    for text in ("support rum-bud with tri", "move rum-bud and use tri to support rum-bud", "tri s rum-bud"):
        d, plans, mem = obey(s, text)
        assert all(x.accepted for x in d), text
        assert not mem.active(s.turn, kind="their_support"), text       # Russia offered nothing
        for p in plans:
            assert p["Rumania"] == "A Rumania -> Budapest", text
            assert p["Trieste"] == "A Trieste supports Rumania -> Budapest", text
    # a hold promised earlier gives way to the supported move
    _, _, mem = obey(s, "hold rum")
    d, plans, _ = obey(s, "tri s rum-bud", None, mem)
    assert all(p["Rumania"] == "A Rumania -> Budapest" for p in plans)
    # "support rum-bud" without saying which unit: whichever of ours can
    d, plans, _ = obey(s, "please support rum-bud")
    assert d[0].accepted and all(p["Rumania"] == "A Rumania -> Budapest" for p in plans)
    assert all(any("supports Rumania -> Budapest" in o for o in p.values()) for p in plans)


def test_leaving_a_region(gmap, game_json):
    """S1904: "move out of the balkans" named no territory and was dropped."""
    s = make_state(gmap, game_json, "Italy", turn=6, turn_text="Spring, 1904", units=[
        ("Italy", "Army", "Serbia"), ("Italy", "Fleet", "Bulgaria (South Coast)"), ("Italy", "Army", "Venice")])
    d, plans, _ = obey(s, "Move out of the balkans")
    assert sorted(gmap.name(x.proposal.unit) for x in d) == ["Bulgaria", "Serbia"]
    balkans = {"Serbia", "Bulgaria", "Rumania", "Greece", "Albania"}
    for p in plans:
        for unit in ("Serbia", "Bulgaria (South Coast)"):
            assert " -> " in p[unit] and p[unit].split(" -> ")[1].split(" (")[0] not in balkans, p


def test_impossible_orders_are_refused_honestly(gmap, game_json):
    s = make_state(gmap, game_json, "Italy", units=[("Italy", "Army", "Venice"), ("Italy", "Fleet", "Naples")])
    d, _, mem = obey(s, "move ven-mun, nap convoy ven-tun")
    assert not any(x.accepted for x in d)
    assert [x.reason for x in d] == ["A Venice can't reach Munich this turn", "F Naples can't convoy that army"]
    # a unit that isn't ours (the model may still name one)
    llm = FakeLLM({"summary": "", "proposals": [{"type": "order", "unit": "Rumania", "action": "hold"}]})
    d, _, mem = obey(s, "can you hold that unit", llm, mem)
    assert [x.reason for x in d] == ["we have no unit in Rumania"]
    assert not mem.active(s.turn, kind="order")


def test_model_reads_with_board_and_conversation(gmap, game_json):
    s = make_state(gmap, game_json, "Italy", units=[("Italy", "Army", "Serbia"), ("Russia", "Army", "Galicia")])
    mem = GameMemory(game_id=1, country=s.me)
    mem.add_message(RUSSIA, "Russia", "get out of the balkans", 0)
    mem.add_message(RUSSIA, "Italy", "Which units do you mean?", 0)
    mem.add_message(RUSSIA, "Russia", "all of them", 0)
    llm = FakeLLM({"summary": "", "proposals": [{"type": "order", "unit": "Serbia", "action": "leave"}]})
    nego = Negotiator(llm, s, mem, persona="obedient")
    interp = nego.interpret(RUSSIA, "all of them")
    prompt = llm.prompts[0]
    assert "Your units: A Serbia" in prompt and "Russia's units: A Galicia" in prompt
    assert "Russia: get out of the balkans\nItaly: Which units do you mean?\n" in prompt
    assert prompt.count("all of them") == 1                    # the new message isn't repeated as history
    assert described(gmap, interp.proposals) == [("order", "leave", "Serbia", None, None)]


def test_reply_states_the_orders_exactly(gmap, game_json):
    s = make_state(gmap, game_json, "Italy", units=[("Italy", "Army", "Rumania"), ("Italy", "Army", "Trieste"),
                                                    ("Austria", "Army", "Budapest")])
    llm = FakeLLM(reply="Of course, Russia! Consider it done.")
    mem = GameMemory(game_id=1, country=s.me)
    nego = Negotiator(llm, s, mem, persona="obedient")
    text = "support rum-bud with tri"
    decisions = nego.decide(RUSSIA, nego.interpret(RUSSIA, text), None)
    reply = nego.compose_reply(RUSSIA, text, decisions)
    assert reply.endswith("Orders: A Rumania -> Budapest; A Trieste supports Rumania -> Budapest.")
    assert "never say you will do anything that isn't listed" in llm.prompts[-1]
    # and without a model, the template says the same
    plain = Negotiator(None, s, GameMemory(game_id=1, country=s.me), persona="obedient")
    reply = plain.compose_reply(RUSSIA, text, plain.decide(RUSSIA, plain.interpret(RUSSIA, text), None))
    assert reply == "Agreed: A Rumania -> Budapest; A Trieste supports Rumania -> Budapest."


def test_planner_reports_promises_it_cannot_keep(gmap, game_json):
    s = make_state(gmap, game_json, "England", units=[("England", "Fleet", "London")])
    rel = Relations(promised_orders=[PromisedOrder(RUSSIA, gmap.find("Edinburgh"), "hold")])
    assert Planner(s, rel, seed=1).plan().broken == [
        "Russia asked for hold by our unit in Edinburgh: we have no unit there"]


def test_model_orders_for_other_units_survive_written_ones(gmap, game_json):
    s = make_state(gmap, game_json, "Italy", units=[("Italy", "Army", "Rumania"), ("Italy", "Army", "Venice"),
                                                    ("Italy", "Fleet", "Naples")])
    llm = FakeLLM({"summary": "", "proposals": [
        {"type": "order", "unit": "Rumania", "action": "hold"},               # contradicts the written order
        {"type": "order", "unit": "Venice", "action": "hold"},
        {"type": "order", "unit": "Naples", "action": "hold"}]})
    interp = Negotiator(llm, s, GameMemory(game_id=1, country=s.me), persona="obedient").interpret(
        RUSSIA, "rum-bud, the rest hold")
    assert sorted(described(gmap, interp.proposals)) == [
        ("order", "hold", "Naples", None, None), ("order", "hold", "Venice", None, None),
        ("order", "move", "Rumania", None, "Budapest")]


def test_promises_keep_the_players_words(gmap, game_json, tmp_path):
    s = make_state(gmap, game_json, "Italy", units=[("Italy", "Army", "Rumania"), ("Italy", "Army", "Trieste"),
                                                    ("Austria", "Army", "Budapest")])
    _, _, mem = obey(s, "support rum-bud with tri")
    path = tmp_path / "game.json"
    mem.save(path)
    orders = GameMemory.load(path, 1, s.me).active(s.turn, kind="order")
    assert sorted(gmap.name(a.frm) for a in orders) == ["Rumania", "Trieste"]
    assert all(a.source == "support rum-bud with tri" for a in orders)
    promised = mem.relations(s.turn, f"{s.turn}-{s.phase}").promised_orders
    assert all(po.source == "support rum-bud with tri" for po in promised)
    # and a broken promise is reported with them
    rel = Relations(promised_orders=[PromisedOrder(RUSSIA, gmap.find("Venice"), "hold", source="hold ven")])
    assert Planner(s, rel, seed=1).plan().broken == [
        'Russia asked for hold by our unit in Venice ("hold ven"): we have no unit there']
