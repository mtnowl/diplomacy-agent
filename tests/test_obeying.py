"""The obedient persona carrying out what a player tells it, using the commands that went wrong in a real game.

The language model's reading of each message is given (FakeLLM); these tests are about what the bot does with it.
How well the model itself reads messages is measured by tools/eval_reading.py."""
import pytest
from conftest import COUNTRIES, make_state

from diplobot.llm import LLMError
from diplobot.memory import GameMemory
from diplobot.press import Negotiator
from diplobot.strategy import Planner, PromisedOrder, Relations

RUSSIA = COUNTRIES["Russia"]
ENGLAND = COUNTRIES["England"]
BALKANS = ["Serbia", "Bulgaria", "Rumania", "Greece", "Albania"]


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


def said(*proposals, **fields):
    """A model that reads the message as these proposals."""
    return FakeLLM({"summary": "", "proposals": list(proposals), **fields})


def order(unit, action, frm=None, to=None, territories=None):
    """An order for one of our units as the model returns it."""
    return {"type": "order", "unit": unit, "action": action, "from": frm, "to": to, "territories": territories or []}


def described(gmap, props):
    n = lambda t: gmap.name(t) if t else None   # noqa: E731
    return [(p.type, p.action, n(p.unit), n(p.frm), n(p.to)) for p in props]


def obey(s, text, llm, mem=None, sender=RUSSIA):
    """Read, decide and plan as the bot does; returns (decisions, by-unit orders over a few seeds, memory)."""
    mem = mem or GameMemory(game_id=1, country=s.me)
    mem.add_message(sender, s.map.country_name(sender), text, s.turn)
    nego = Negotiator(llm, s, mem, persona="obedient")
    decisions = nego.decide(sender, nego.interpret(sender, text), None)
    plans = [Planner(s, mem.relations(s.turn, f"{s.turn}-{s.phase}"), seed=seed).plan() for seed in range(12)]
    assert all(p.broken == [] for p in plans), plans[0].broken
    return decisions, [{s.map.name(o.terr): o.describe(s) for o in p.orders} for p in plans], mem


def test_the_latest_request_for_a_unit_wins(gmap, game_json):
    """S1902: "move out of denmark", then a hold, then the correction."""
    s = make_state(gmap, game_json, "Germany", turn=2, turn_text="Spring, 1902", units=[
        ("Germany", "Fleet", "Denmark"), ("Germany", "Army", "Kiel"), ("Germany", "Army", "Munich")])
    leave = said(order("Denmark", "leave"))
    d, plans, mem = obey(s, "move out of denmark", leave)
    assert d[0].accepted and d[0].proposal.action == "leave"
    assert all(p["Denmark"].startswith("F Denmark -> ") for p in plans)
    d, plans, _ = obey(s, "hold den", said(order("Denmark", "hold")), mem)
    assert all(p["Denmark"] == "F Denmark holds" for p in plans)
    d, plans, _ = obey(s, "I said move out of denmark, not keep your fleet there", leave, mem)
    assert all(p["Denmark"].startswith("F Denmark -> ") for p in plans)


def test_the_older_move_request_reads_as_an_order(gmap, game_json):
    s = make_state(gmap, game_json, "Germany", units=[("Germany", "Fleet", "Denmark")])
    d, plans, _ = obey(s, "hold den", said({"type": "move_request", "from": "Denmark"}))
    assert d[0].accepted and all(p["Denmark"] == "F Denmark holds" for p in plans)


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
    d, plans, _ = obey(s, "move nth-nwg and ska-nth", said(order("North Sea", "move", to="Norwegian Sea"),
                                                          order("Skagerrack", "move", to="North Sea")))
    assert [o for x in d for o in x.orders] == ["F North Sea -> Norwegian Sea", "F Skagerrack -> North Sea"]
    for p in plans:
        assert p["North Sea"] == "F North Sea -> Norwegian Sea" and p["Skagerrack"] == "F Skagerrack -> North Sea"


def test_supporting_our_own_unit(gmap, game_json):
    """F1905: "support rum-bud with tri" was refused ("no foreign unit to support")."""
    s = make_state(gmap, game_json, "Italy", turn=9, turn_text="Autumn, 1905", units=[
        ("Italy", "Army", "Rumania"), ("Italy", "Army", "Trieste"), ("Italy", "Army", "Venice"),
        ("Austria", "Army", "Budapest"), ("Austria", "Army", "Vienna")])
    support = said(order("Trieste", "support", frm="Rumania", to="Budapest"))
    d, plans, mem = obey(s, "tri s rum-bud", support)
    assert all(x.accepted for x in d)
    for p in plans:
        # supporting our own unit into somewhere means that unit moves there too
        assert p["Rumania"] == "A Rumania -> Budapest" and p["Trieste"] == "A Trieste supports Rumania -> Budapest"
    # a hold promised earlier gives way to the supported move
    _, _, mem = obey(s, "hold rum", said(order("Rumania", "hold")))
    d, plans, _ = obey(s, "tri s rum-bud", support, mem)
    assert all(p["Rumania"] == "A Rumania -> Budapest" for p in plans)
    # "support rum-bud" without saying which unit: whichever of ours can
    d, plans, _ = obey(s, "please support rum-bud", said({"type": "support_request", "from": "Rumania",
                                                          "to": "Budapest"}))
    assert d[0].accepted and all(p["Rumania"] == "A Rumania -> Budapest" for p in plans)
    assert all(any("supports Rumania -> Budapest" in o for o in p.values()) for p in plans)


def test_leaving_a_region(gmap, game_json):
    """S1904: "move out of the balkans" named no territory and was dropped."""
    s = make_state(gmap, game_json, "Italy", turn=6, turn_text="Spring, 1904", units=[
        ("Italy", "Army", "Serbia"), ("Italy", "Fleet", "Bulgaria (South Coast)"), ("Italy", "Army", "Venice")])
    d, plans, _ = obey(s, "Move out of the balkans", said(order("Serbia", "leave", territories=BALKANS),
                                                          order("Bulgaria", "leave", territories=BALKANS)))
    assert sorted(gmap.name(x.proposal.unit) for x in d) == ["Bulgaria", "Serbia"]
    for p in plans:
        for unit in ("Serbia", "Bulgaria (South Coast)"):
            assert " -> " in p[unit] and p[unit].split(" -> ")[1].split(" (")[0] not in BALKANS, p


def test_impossible_orders_are_refused_honestly(gmap, game_json):
    s = make_state(gmap, game_json, "Italy", units=[("Italy", "Army", "Venice"), ("Italy", "Fleet", "Naples")])
    d, _, mem = obey(s, "move ven-mun, nap convoy ven-tun", said(
        order("Venice", "move", to="Munich"), order("Naples", "convoy", frm="Venice", to="Tunis")))
    assert not any(x.accepted for x in d)
    assert [x.reason for x in d] == ["A Venice can't reach Munich this turn", "F Naples can't convoy that army"]
    # a unit that isn't ours (the model may still name one)
    d, _, mem = obey(s, "can you hold rum", said(order("Rumania", "hold")), mem)
    assert [x.reason for x in d] == ["we have no unit in Rumania"]
    assert not mem.active(s.turn, kind="order")


def test_supports_a_convoyed_move(gmap, game_json):
    """A1901: "A Bur support A Yor -> Bel (via convoy)" was refused as impossible."""
    s = make_state(gmap, game_json, "France", turn=1, turn_text="Autumn, 1901", units=[
        ("France", "Army", "Burgundy"), ("England", "Army", "Yorkshire"), ("England", "Fleet", "North Sea")])
    d, plans, _ = obey(s, "A Bur support A Yor -> Bel (via convoy)",
                       said(order("Burgundy", "support", frm="Yorkshire", to="Belgium")), sender=ENGLAND)
    assert d[0].accepted, d[0].reason
    assert all(p["Burgundy"] == "A Burgundy supports Yorkshire -> Belgium (via convoy)" for p in plans)


def test_model_reads_with_board_and_conversation(gmap, game_json):
    s = make_state(gmap, game_json, "Italy", units=[("Italy", "Army", "Serbia"), ("Russia", "Army", "Galicia")])
    mem = GameMemory(game_id=1, country=s.me)
    mem.add_message(RUSSIA, "Russia", "get out of the balkans", 0)
    mem.add_message(RUSSIA, "Italy", "Which units do you mean?\n\nOrders: A Ser H.", 0)
    mem.add_message(RUSSIA, "Russia", "all of them", 0)
    llm = said(order("Serbia", "leave"))
    nego = Negotiator(llm, s, mem, persona="obedient")
    interp = nego.interpret(RUSSIA, "all of them")
    prompt = llm.prompts[0]
    assert "Your units: A Serbia" in prompt and "Russia's units: A Galicia" in prompt
    # each message marked with its turn, and without the orders listed under our replies (they were for that turn)
    assert "[Spring 1901] Russia: get out of the balkans\n[Spring 1901] Italy: Which units do you mean?\n" in prompt
    assert prompt.count("all of them") == 1                    # the new message isn't repeated as history
    assert described(gmap, interp.proposals) == [("order", "leave", "Serbia", None, None)]


def test_reply_states_the_orders_exactly(gmap, game_json):
    s = make_state(gmap, game_json, "Italy", units=[("Italy", "Army", "Rumania"), ("Italy", "Army", "Trieste"),
                                                    ("Austria", "Army", "Budapest")])
    text = "support rum-bud with tri"
    reading = {"summary": "", "proposals": [order("Trieste", "support", frm="Rumania", to="Budapest")]}
    llm = FakeLLM(reading, reply="Of course, Russia! Consider it done.")
    nego = Negotiator(llm, s, GameMemory(game_id=1, country=s.me), persona="obedient")
    reply = nego.compose_reply(RUSSIA, text, nego.decide(RUSSIA, nego.interpret(RUSSIA, text), None))
    assert reply.endswith("Orders: A Rumania -> Budapest; A Trieste supports Rumania -> Budapest.")
    assert "never say you will do anything that isn't listed" in llm.prompts[-1]
    # and when the model can't write, the template says the same
    decisions = Negotiator(FakeLLM(reading), s, GameMemory(game_id=1, country=s.me), persona="obedient")
    decisions = decisions.decide(RUSSIA, decisions.interpret(RUSSIA, text), None)
    plain = Negotiator(None, s, GameMemory(game_id=1, country=s.me), persona="obedient")
    assert plain.compose_reply(RUSSIA, text, decisions) == \
        "Agreed: A Rumania -> Budapest; A Trieste supports Rumania -> Budapest."


def test_planner_reports_promises_it_cannot_keep(gmap, game_json):
    s = make_state(gmap, game_json, "England", units=[("England", "Fleet", "London")])
    rel = Relations(promised_orders=[PromisedOrder(RUSSIA, gmap.find("Edinburgh"), "hold")])
    assert Planner(s, rel, seed=1).plan().broken == [
        "Russia asked for hold by our unit in Edinburgh: we have no unit there"]


def test_promises_keep_the_players_words(gmap, game_json, tmp_path):
    s = make_state(gmap, game_json, "Italy", units=[("Italy", "Army", "Rumania"), ("Italy", "Army", "Trieste"),
                                                    ("Austria", "Army", "Budapest")])
    _, _, mem = obey(s, "support rum-bud with tri", said(order("Trieste", "support", frm="Rumania", to="Budapest")))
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


def test_a_keep_out_is_kept(gmap, game_json):
    """S1901: England wrote "don't go to eng". The prompt tells the model that is a keep-out, not orders to hold."""
    s = make_state(gmap, game_json, "France", units=[
        ("France", "Fleet", "Brest"), ("France", "Army", "Paris"), ("France", "Army", "Marseilles"),
        ("England", "Fleet", "London")])
    d, plans, _ = obey(s, "don't go to eng", said({"type": "dmz", "territories": ["English Channel"]}),
                       sender=ENGLAND)
    assert [(x.proposal.type, [gmap.name(t) for t in x.proposal.territories], x.accepted) for x in d] == [
        ("dmz", ["English Channel"], True)]
    assert not any("English Channel" in o for p in plans for o in p.values())


def test_an_order_read_from_the_conversation_counts(gmap, game_json):
    """A correction names no unit ("I said move out, not hold"): the model reads which one from the conversation, and
    that reading stands, though the message itself mentions no territory."""
    s = make_state(gmap, game_json, "France", units=[
        ("France", "Fleet", "Brest"), ("France", "Army", "Paris"), ("France", "Army", "Marseilles")])
    d, plans, _ = obey(s, "I said move out, not hold", said(order("Paris", "leave")), sender=ENGLAND)
    assert [(x.proposal.type, x.proposal.action, gmap.name(x.proposal.unit), x.accepted) for x in d] == [
        ("order", "leave", "Paris", True)]
    assert all(p["Paris"].startswith("A Paris -> ") for p in plans), plans[0]


def test_the_model_reading_is_the_only_one(gmap, game_json):
    s = make_state(gmap, game_json, "Russia", units=[("Russia", "Fleet", "Sweden"), ("Russia", "Fleet", "Norway")])

    def read(llm, text):
        return Negotiator(llm, s, GameMemory(game_id=1, country=s.me), persona="obedient").interpret(ENGLAND, text)

    # the reading stands as given: nothing in the text overrides it or adds to it
    interp = read(said({"type": "dmz", "territories": ["Finland", "North Sea"]}), "swe-fin, nwy-nth. peace?")
    assert [(p.type, sorted(gmap.name(t) for t in p.territories)) for p in interp.proposals] == [
        ("dmz", ["Finland", "North Sea"])]
    interp = read(said({"type": "directive", "action": "attack", "against": "Germany", "exclusive": True}),
                  "go after germany")
    assert interp.proposals[0].exclusive
    # their answer to our proposal is the model's too
    interp = read(said(answer_to_our_proposal="partial", accepted_kinds=["peace"]), "yes to peace, no to the rest")
    assert interp.answer_to_ours == "partial" and interp.accepted_kinds == ["peace"]

    # no model, or a model that can't answer, is an error, not a guess
    class Broken(FakeLLM):
        def chat_json(self, messages, **kw):
            raise LLMError("connection refused")
    with pytest.raises(LLMError):
        read(Broken(), "swe-fin")
    with pytest.raises(LLMError):
        read(None, "swe-fin")


def test_the_reply_writer_sees_old_orders_as_past(gmap, game_json):
    """A1902: asked to "focus on italy", France "confirmed" the holds it had promised in Spring 1901, copied from the
    orders listed under its old reply."""
    s = make_state(gmap, game_json, "France", turn=3, turn_text="Autumn, 1902")
    mem = GameMemory(game_id=1, country=s.me)
    mem.add_message(ENGLAND, "England", "don't go to eng", 0)
    mem.add_message(ENGLAND, "France", "Happy to oblige.\n\nOrders: F Brest holds; A Paris holds.", 0)
    mem.add_message(ENGLAND, "England", "focus on italy", 3)
    llm = said({"type": "directive", "action": "attack", "against": "Italy", "exclusive": True})
    nego = Negotiator(llm, s, mem, persona="obedient")
    nego.compose_reply(ENGLAND, "focus on italy", nego.decide(ENGLAND, nego.interpret(ENGLAND, "focus on italy"), None))
    prompt = llm.prompts[-1]
    assert "[Spring 1901] France: Happy to oblige." in prompt and "Brest holds" not in prompt
    assert "[Autumn 1902] England: focus on italy" in prompt and "it is now Autumn, 1902" in prompt
    assert "attack Italy and leave everyone else alone" in prompt


def test_supporting_their_unit(gmap, game_json):
    """The model reads every support as an order; whose unit is supported decides what kind of request it is."""
    germany = COUNTRIES["Germany"]
    s = make_state(gmap, game_json, "France", units=[
        ("France", "Army", "Paris"), ("France", "Army", "Marseilles"), ("France", "Fleet", "Brest"),
        ("Germany", "Army", "Munich")])
    # told which unit: exactly that one, and the planner gives the order
    d, plans, _ = obey(s, "Could Marseilles support my army in Munich into Burgundy?",
                       said(order("Marseilles", "support", frm="Munich", to="Burgundy")), sender=germany)
    assert d[0].accepted and d[0].orders == ["A Marseilles supports Munich -> Burgundy"]
    assert all(p["Marseilles"] == "A Marseilles supports Munich -> Burgundy" for p in plans)
    # not told: whichever of ours can, as a support request
    d, _, _ = obey(s, "pls support mun-bur", said(order(None, "support", frm="Munich", to="Burgundy")),
                   sender=germany)
    assert d[0].proposal.type == "support_request" and d[0].accepted
    # a standard bot weighs it as a support request, named unit or not
    nego = Negotiator(said(order("Marseilles", "support", frm="Munich", to="Burgundy")), s,
                      GameMemory(game_id=1, country=s.me))
    d = nego.decide(germany, nego.interpret(germany, "mar s mun-bur"), None)
    assert d[0].proposal.type == "support_request"
