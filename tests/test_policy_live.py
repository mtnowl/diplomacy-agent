"""Against a running policy service: DIPLOBOT_POLICY_URL=http://localhost:8765 pytest tests/test_policy_live.py

(`docker compose up -d policy` starts one.) Skipped when the variable isn't set.
"""
import os

import pytest

from conftest import COUNTRIES, make_state
from diplobot.orders import build_options, build_sites, destroy_options, retreat_options, unit_options
from diplobot.policy import PolicyClient, PolicyPlanner
from diplobot.strategy import PromisedOrder, Relations

URL = os.environ.get("DIPLOBOT_POLICY_URL")
pytestmark = pytest.mark.skipif(not URL, reason="DIPLOBOT_POLICY_URL not set")


@pytest.fixture(scope="module")
def client():
    c = PolicyClient(URL)
    assert c.health(), f"no policy service at {URL}"
    return c


def plan_for(state, client, rel=None):
    p = PolicyPlanner(state, rel or Relations(), client)
    plan = p.plan()
    assert any("policy network" in n for n in plan.notes), plan.notes   # not the heuristic fallback
    return plan


@pytest.mark.parametrize("country", list(COUNTRIES))
def test_opening_orders_are_legal(gmap, game_json, client, country):
    s = make_state(gmap, game_json, country)
    plan = plan_for(s, client)
    assert len(plan.orders) == len(s.my_units)
    for o in plan.orders:
        u = s.unit_at(o.terr)
        assert o in unit_options(s, u)
    assert not any("couldn't play" in n for n in plan.notes), plan.notes


def test_forced_orders_and_dmz_hold_over_many_samples(gmap, game_json, client):
    s = make_state(gmap, game_json, "France")
    rel = Relations(promised_orders=[PromisedOrder(COUNTRIES["England"], gmap.find("Paris"), "move",
                                                   gmap.find("Picardy"))],
                    dmz={gmap.find("Burgundy")}, peace={COUNTRIES["Italy"]})
    for _ in range(10):
        plan = plan_for(s, client, rel)
        by = {gmap.name(o.terr): o for o in plan.orders}
        assert by["Paris"].type == "Move" and gmap.name(by["Paris"].to) == "Picardy"
        for o in plan.orders:
            assert not (o.type == "Move" and gmap.parent(o.to) == gmap.find("Burgundy"))
            # at peace with Italy: never into its units or centres
            italian = {gmap.parent(u.terr) for u in s.units_of(COUNTRIES["Italy"])}
            italian |= {t for t, c in s.sc_owner.items() if c == COUNTRIES["Italy"]}
            assert not (o.type in ("Move", "Support move") and gmap.parent(o.to) in italian)


def test_a_unit_in_a_dmz_moves_out(gmap, game_json, client):
    s = make_state(gmap, game_json, "Germany", turn=1, turn_text="Autumn, 1901", units=[
        ("Germany", "Army", "Burgundy"), ("Germany", "Army", "Munich"), ("Germany", "Fleet", "Denmark"),
        ("France", "Army", "Paris"), ("France", "Army", "Marseilles")])
    rel = Relations(dmz={gmap.find("Burgundy")}, peace={COUNTRIES["France"]})
    for _ in range(5):
        plan = plan_for(s, client, rel)
        bur = next(o for o in plan.orders if gmap.name(o.terr) == "Burgundy")
        assert bur.type == "Move" and gmap.parent(bur.to) not in {gmap.find("Paris"), gmap.find("Marseilles")}


def test_retreats(gmap, game_json, client):
    s = make_state(gmap, game_json, "Austria", phase="Retreats", turn=2, turn_text="Spring, 1902", units=[
        ("Austria", "Army", "Vienna", True), ("Italy", "Army", "Vienna"), ("Russia", "Army", "Galicia"),
        ("Austria", "Army", "Serbia"), ("Austria", "Fleet", "Trieste")])
    plan = plan_for(s, client)
    assert len(plan.orders) == 1 and plan.orders[0] in retreat_options(s, s.my_retreating_units[0])


def test_builds(gmap, game_json, client):
    s = make_state(gmap, game_json, "Russia", phase="Builds", turn=1, turn_text="Autumn, 1901",
                   units=[("Russia", "Army", "Rumania"), ("Russia", "Fleet", "Sweden")],
                   owners={"Moscow": "Russia", "Warsaw": "Russia", "St. Petersburg": "Russia",
                           "Sevastopol": "Russia", "Rumania": "Russia", "Sweden": "Russia"},
                   slots=[{"type": "Build Army"}] * 4)
    plan = plan_for(s, client)
    opts = [o for site in build_sites(s) for o in build_options(s, site)]
    assert len(plan.orders) == 4
    assert all(o in opts or o.type == "Wait" for o in plan.orders)
    assert sum(o.type != "Wait" for o in plan.orders) >= 3


def test_destroys(gmap, game_json, client):
    s = make_state(gmap, game_json, "Italy", phase="Builds", turn=3, turn_text="Autumn, 1902",
                   units=[("Italy", "Army", "Venice"), ("Italy", "Army", "Rome"), ("Italy", "Fleet", "Naples")],
                   owners={"Venice": "Italy", "Rome": "Italy", "Naples": "Italy"},
                   slots=[{"type": "Destroy"}])
    s.sc_owner.pop(gmap.find("Naples"))
    plan = plan_for(s, client)
    assert len(plan.orders) == 1 and plan.orders[0] in destroy_options(s)
