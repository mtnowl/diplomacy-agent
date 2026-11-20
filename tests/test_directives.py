"""Standing goals a player sets an obedient bot: "attack Italy only", "leave Austria alone", "take Belgium"."""
from conftest import COUNTRIES, make_state
from test_obeying import FakeLLM

from diplobot.bot import _taken
from diplobot.memory import Agreement, GameMemory
from diplobot.press import Interpretation, Negotiator, Proposal
from diplobot.strategy import Planner

RUSSIA, ITALY, FRANCE, GERMANY, AUSTRIA, TURKEY = (COUNTRIES[c] for c in (
    "Russia", "Italy", "France", "Germany", "Austria", "Turkey"))


def goal(action, against=None, territories=None, exclusive=False, also=False):
    """A directive as the model returns it."""
    return {"type": "directive", "action": action, "against": against, "territories": territories or [],
            "exclusive": exclusive, "also": also}


def tell(s, mem, text, *read, llm=None, persona="obedient", sender=RUSSIA):
    """Send the bot a message that the model reads as `read` (directives from goal())."""
    llm = llm or FakeLLM({"summary": "", "proposals": list(read)})
    nego = Negotiator(llm, s, mem, persona=persona, plan_seed=7)
    return nego, nego.decide(sender, nego.interpret(sender, text), None)


def test_attack_italy_only(gmap, game_json):
    """S1904, Austria: "attack italy only" goes after Italy and nobody else."""
    s = make_state(gmap, game_json, "Austria", turn=6, turn_text="Spring, 1904", units=[
        ("Austria", "Army", "Trieste"), ("Austria", "Army", "Vienna"), ("Austria", "Army", "Budapest"),
        ("Italy", "Army", "Venice"), ("Italy", "Army", "Serbia"),
        ("Russia", "Army", "Galicia"), ("Russia", "Army", "Rumania")],
        owners={"Trieste": "Austria", "Vienna": "Austria", "Budapest": "Austria", "Venice": "Italy",
                "Serbia": "Italy", "Rumania": "Russia", "Warsaw": "Russia", "Munich": "Germany",
                "Greece": "Turkey", "Bulgaria": "Turkey"})
    mem = GameMemory(game_id=1, country=s.me)
    _, d = tell(s, mem, "attack italy only", goal("attack", "Italy", exclusive=True))
    assert [(x.proposal.type, x.accepted) for x in d] == [("directive", True)]
    rel = mem.relations(s.turn, "6-Diplomacy")
    assert rel.attack == {ITALY} and rel.exclusive and rel.target == ITALY
    assert rel.spare(RUSSIA) and not rel.friendly(RUSSIA)       # left alone, but still watched
    italian, russian = {gmap.find("Venice"), gmap.find("Serbia")}, {gmap.find("Rumania"), gmap.find("Galicia")}
    for seed in range(12):
        orders = Planner(s, rel, seed=seed).plan().orders
        hits = {gmap.parent(o.to) for o in orders if o.type in ("Move", "Support move")}
        assert not hits & russian, [o.describe(s) for o in orders]
        assert hits & italian, [o.describe(s) for o in orders]


def test_obedient_bots_attack_players_unless_told_not_to(gmap, game_json):
    s = make_state(gmap, game_json, "Austria")
    mem = GameMemory(game_id=1, country=s.me)
    tell(s, mem, "attack italy", goal("attack", "Italy"))
    rel = mem.relations(s.turn, "0-Diplomacy")
    assert not rel.spare(RUSSIA) and not rel.exclusive      # giving orders doesn't buy the player immunity
    tell(s, mem, "don't attack russia", goal("avoid", "Russia"))
    assert mem.relations(s.turn, "0-Diplomacy").spare(RUSSIA)


def test_later_goals_replace_earlier_ones(gmap, game_json):
    s = make_state(gmap, game_json, "Austria")
    mem = GameMemory(game_id=1, country=s.me)
    mem.add_agreement(Agreement(kind="peace", country=ITALY, made_turn=0, expires_turn=4))
    tell(s, mem, "attack italy and germany", goal("attack", "Italy"), goal("attack", "Germany"))
    assert mem.relations(0, "0-Diplomacy").attack == {ITALY, GERMANY}
    assert not mem.active(0, kind="peace", country=ITALY)        # the latest word beats the old pact
    tell(s, mem, "attack turkey", goal("attack", "Turkey"))
    assert mem.relations(0, "0-Diplomacy").attack == {TURKEY}
    tell(s, mem, "attack italy too", goal("attack", "Italy", also=True))
    assert mem.relations(0, "0-Diplomacy").attack == {TURKEY, ITALY}
    _, d = tell(s, mem, "stop attacking italy", goal("cancel", "Italy"))
    assert d[0].accepted and mem.relations(0, "0-Diplomacy").attack == {TURKEY}
    tell(s, mem, "take ven", goal("take", territories=["Venice"]))
    _, d = tell(s, mem, "forget that", goal("cancel"))
    assert d[0].accepted and not mem.active(0, kind="directive")
    _, d = tell(s, mem, "forget that", goal("cancel"))
    assert not d[0].accepted


def test_take_and_defend(gmap, game_json):
    s = make_state(gmap, game_json, "France", units=[
        ("France", "Army", "Picardy"), ("France", "Army", "Burgundy"), ("France", "Army", "Munich"),
        ("Germany", "Army", "Ruhr"), ("Germany", "Army", "Kiel")],
        owners={"Munich": "France", "Paris": "France", "Kiel": "Germany", "Belgium": "Germany"})
    mem = GameMemory(game_id=1, country=s.me)
    tell(s, mem, "take bel and defend munich", goal("take", territories=["Belgium"]),
         goal("defend", territories=["Munich"]))
    rel = mem.relations(0, "0-Diplomacy")
    assert rel.take == {gmap.find("Belgium")} and rel.defend == {gmap.find("Munich")}
    for seed in range(12):
        orders = {gmap.name(o.terr): o for o in Planner(s, rel, seed=seed).plan().orders}
        assert any(o.type == "Move" and gmap.parent(o.to) == gmap.find("Belgium") for o in orders.values())
        assert orders["Munich"].type == "Hold"
    take = next(a for a in mem.agreements if a.action == "take")
    assert not _taken(s, take)
    s.sc_owner[gmap.find("Belgium")] = FRANCE
    assert _taken(s, take)                                      # dropped at the next phase


def test_reply_shows_what_the_goal_means_this_turn(gmap, game_json):
    s = make_state(gmap, game_json, "Austria", units=[
        ("Austria", "Army", "Trieste"), ("Austria", "Army", "Vienna"), ("Italy", "Army", "Venice")],
        owners={"Venice": "Italy", "Trieste": "Austria", "Vienna": "Austria"})
    llm = FakeLLM({"summary": "", "proposals": [goal("attack", "Italy", exclusive=True)]}, reply="Right away!")
    mem = GameMemory(game_id=1, country=s.me)
    nego, d = tell(s, mem, "attack italy only", llm=llm)
    reply = nego.compose_reply(RUSSIA, "attack italy only", d)
    planned = [o.describe(s) for o in Planner(s, mem.relations(0, "0-Diplomacy"), seed=7).plan().orders]
    assert reply.endswith("Plan this turn: " + "; ".join(planned) + ".")
    assert any("Venice" in o for o in planned)
    assert "attack Italy and leave everyone else alone" in llm.prompts[-1]


def test_standard_bots_weigh_goals_as_alliances(gmap, game_json):
    s = make_state(gmap, game_json, "Austria")
    mem = GameMemory(game_id=1, country=s.me)
    nego = Negotiator(None, s, mem, persona=None)
    d = nego.decide(RUSSIA, Interpretation("", [Proposal("directive", action="attack", against=ITALY),
                                                Proposal("directive", action="take", territories=[1])]), None)
    assert [x.proposal.type for x in d] == ["alliance", "directive"]
    assert not d[1].accepted and not mem.active(0, kind="directive")


def test_calling_off_comes_first(gmap, game_json):
    s = make_state(gmap, game_json, "Austria")
    mem = GameMemory(game_id=1, country=s.me)
    tell(s, mem, "attack italy", goal("attack", "Italy"))
    _, d = tell(s, mem, "ok change of plan, never mind Italy, hit Turkey instead", goal("attack", "Turkey"),
                goal("cancel", "Italy"))
    assert [(x.proposal.action, x.accepted) for x in d] == [("cancel", True), ("attack", True)]
    assert mem.relations(0, "0-Diplomacy").attack == {TURKEY}
