"""The bot's own goals: a power to expand against and centres to go for, chosen and revised as the game goes on."""
from conftest import COUNTRIES, make_state
from test_obeying import FakeLLM
from test_policy import FakeClient, by_unit

from diplobot.bot import review_goals
from diplobot.memory import Agreement, GameMemory
from diplobot.press import Interpretation, Negotiator, Proposal
from diplobot.policy import PolicyPlanner
from diplobot.press import plan_brief
from diplobot.strategy import Plan, Relations, choose_target

RUSSIA, ITALY, TURKEY = (COUNTRIES[c] for c in ("Russia", "Italy", "Turkey"))


def crowded(gmap, game_json, **kw):
    """S1902-ish: Austria with Italy, Russia and Turkey all next door."""
    return make_state(gmap, game_json, "Austria", units=[
        ("Austria", "Army", "Vienna"), ("Austria", "Army", "Serbia"), ("Austria", "Army", "Galicia"),
        ("Italy", "Army", "Venice"), ("Italy", "Army", "Tyrolia"), ("Russia", "Army", "Ukraine"),
        ("Russia", "Fleet", "Rumania"), ("Turkey", "Army", "Bulgaria"), ("Turkey", "Fleet", "Greece")],
        owners={"Vienna": "Austria", "Budapest": "Austria", "Trieste": "Austria", "Serbia": "Austria",
                "Venice": "Italy", "Rome": "Italy", "Naples": "Italy", "Rumania": "Russia", "Warsaw": "Russia",
                "Sevastopol": "Russia", "Moscow": "Russia", "Bulgaria": "Turkey", "Greece": "Turkey",
                "Constantinople": "Turkey", "Ankara": "Turkey", "Smyrna": "Turkey"}, **kw)


def review(s, mem, grudges=False, players_first=False):
    rel = mem.relations(s.turn, f"{s.turn}-{s.phase}")
    review_goals(s, mem, rel, grudges, players_first)
    return rel


def test_goals_are_chosen_at_the_start(gmap, game_json):
    s = make_state(gmap, game_json, "Austria")
    mem = GameMemory(game_id=1, country=s.me)
    rel = review(s, mem)
    assert mem.target in s.neighbours_of(s.me) and rel.target == mem.target
    names = {gmap.name(t) for t in mem.aims}
    assert len(names) == 3 and {"Serbia", "Rumania"} <= names     # the neutral centres next door come first
    assert all(s.sc_owner.get(t) in (None, mem.target) for t in mem.aims)
    assert rel.aims == set(mem.aims) and mem.goals_turn == 0


def test_goals_hold_through_the_year_and_are_replaced_once_done(gmap, game_json):
    s = make_state(gmap, game_json, "Austria")
    mem = GameMemory(game_id=1, country=s.me)
    review(s, mem)
    target, aims = mem.target, list(mem.aims)
    fall = make_state(gmap, game_json, "Austria", turn=1, turn_text="Autumn, 1901")
    review(fall, mem)
    assert (mem.target, mem.aims) == (target, aims)
    fall.sc_owner[aims[0]] = fall.me                            # taken: no longer a goal
    review(fall, mem)
    assert mem.aims == aims[1:]
    for t in aims[1:]:
        fall.sc_owner[t] = fall.me
    review(fall, mem)
    assert mem.aims and not set(mem.aims) & set(aims)           # all done: new ones


def test_a_target_that_becomes_an_ally_or_off_limits_is_replaced_at_once(gmap, game_json):
    s = crowded(gmap, game_json, turn=3, turn_text="Autumn, 1902")
    mem = GameMemory(game_id=1, country=s.me, target=ITALY, goals_turn=2)
    mem.add_agreement(Agreement(kind="alliance", country=ITALY, made_turn=1, expires_turn=5))
    review(s, mem)
    assert mem.target not in (ITALY, None)
    mem.target = RUSSIA
    mem.add_agreement(Agreement(kind="directive", country=ITALY, made_turn=1, expires_turn=99, action="avoid",
                                against=RUSSIA))
    review(s, mem)
    assert mem.target not in (ITALY, RUSSIA, None)


def test_choosing_a_target_holds_no_grudges_unless_the_persona_does(gmap, game_json):
    s = crowded(gmap, game_json)
    best = choose_target(s, Relations(), grudges=False)
    other = next(c for c in sorted(s.neighbours_of(s.me)) if c != best)
    rel = Relations(enemies={other})
    assert choose_target(s, rel, grudges=False) == best
    assert choose_target(s, rel, grudges=True) == other


def test_the_target_is_kept_unless_another_is_clearly_better(gmap, game_json):
    s = crowded(gmap, game_json)
    best = choose_target(s, Relations(), grudges=False)
    other = next(c for c in sorted(s.neighbours_of(s.me)) if c != best)
    assert choose_target(s, Relations(), grudges=False, current=other, stickiness=100) == other
    assert choose_target(s, Relations(), grudges=False, current=other, stickiness=0) == best


def test_players_can_call_off_the_bots_own_goals(gmap, game_json):
    s = make_state(gmap, game_json, "Austria")
    mem = GameMemory(game_id=1, country=s.me)
    review(s, mem)
    nego = Negotiator(FakeLLM(), s, mem, persona="obedient")
    target, serbia = mem.target, gmap.find("Serbia")
    d = nego.decide(RUSSIA, Interpretation("", [Proposal("directive", action="cancel", against=target)]), None)
    assert d[0].accepted
    assert mem.relations(0, "0-Diplomacy").spared == {target}    # "stop attacking X": leave X alone
    d = nego.decide(RUSSIA, Interpretation("", [Proposal("directive", action="cancel", territories=[serbia])]), None)
    assert d[0].accepted and serbia not in mem.aims
    review(s, mem)
    assert mem.target != target
    spring = make_state(gmap, game_json, "Austria", turn=2, turn_text="Spring, 1902")
    review(spring, mem)
    assert serbia not in mem.aims                                # not taken up again at the next review
    nego.decide(RUSSIA, Interpretation("", [Proposal("directive", action="take", territories=[serbia])]), None)
    assert serbia not in mem.skip_aims                           # until a player asks for it


def test_player_goals_dont_replace_the_bots_own_target(gmap, game_json):
    s = make_state(gmap, game_json, "Austria")
    mem = GameMemory(game_id=1, country=s.me, target=ITALY)
    nego = Negotiator(FakeLLM(), s, mem, persona="obedient")
    nego.decide(RUSSIA, Interpretation("", [Proposal("directive", action="attack", against=TURKEY)]), None)
    rel = mem.relations(0, "0-Diplomacy")
    assert rel.attack == {TURKEY} and rel.target == ITALY


def test_own_goals_weigh_less_than_a_players(gmap, game_json):
    s = make_state(gmap, game_json, "Austria")
    close = [{"orders": ["A VIE - GAL", "A BUD - SER", "F TRI - ALB"], "logprob": -0.5},
             {"orders": ["A VIE - TYR", "A BUD - SER", "F TRI - VEN"], "logprob": -1.2}]
    far = [close[0], {**close[1], "logprob": -1.8}]
    venice = lambda rel, samples: by_unit(PolicyPlanner(s, rel, FakeClient(samples)).plan(), s)["Trieste"]  # noqa
    assert venice(Relations(), close) == "F Trieste -> Albania"
    assert venice(Relations(target=ITALY), close) == "F Trieste -> Venice"
    assert venice(Relations(aims={gmap.find("Venice")}), close) == "F Trieste -> Venice"
    assert venice(Relations(target=ITALY), far) == "F Trieste -> Albania"
    assert venice(Relations(attack={ITALY}), far) == "F Trieste -> Venice"


def test_a_players_goals_take_clear_priority_for_a_persona_that_puts_players_first(gmap, game_json):
    s = make_state(gmap, game_json, "Austria")
    mem = GameMemory(game_id=1, country=s.me)
    review(s, mem, players_first=True)
    assert mem.target == ITALY and gmap.find("Venice") in mem.aims        # its own: go after Italy, Venice too
    own = (mem.target, list(mem.aims))
    nego = Negotiator(FakeLLM(), s, mem, persona="obedient")
    nego.decide(RUSSIA, Interpretation("", [Proposal("directive", action="attack", against=TURKEY)]), None)
    rel = review(s, mem, players_first=True)
    assert rel.target is None and rel.held_target == ITALY               # its own target waits
    assert rel.aims == {t for t in own[1] if s.sc_owner.get(t) is None}  # only centres that don't compete
    assert "Italy later: on hold while players' goals come first" in plan_brief(s, rel, Plan(orders=[]))
    assert (mem.target, mem.aims) == own                                 # kept, not overwritten
    assert review(s, mem, players_first=False).target == ITALY           # a persona that doesn't defer
    nego.decide(RUSSIA, Interpretation("", [Proposal("directive", action="cancel", against=TURKEY)]), None)
    rel = review(s, mem, players_first=True)
    assert rel.target == ITALY and rel.held_target is None and rel.aims == set(own[1])   # back once it ends
