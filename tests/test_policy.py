"""The policy-network planner: translation to and from DipNet notation, and how agreements become constraints.

The network itself runs in its own service; these tests use a fake client. tests/test_policy_live.py talks to a
real one when DIPLOBOT_POLICY_URL is set.
"""
import pytest

from conftest import COUNTRIES, make_state
from diplobot.dipnet import DipNetMap, game_json as to_game_json, match, parse, phase_name, to_dipnet, unit_of
from diplobot.orders import retreat_options, unit_options
from diplobot.policy import PolicyError, PolicyPlanner, PolicySettings, make_planner
from diplobot.strategy import Planner, PromisedOrder, Relations


class FakeClient:
    def __init__(self, samples=None, error=None):
        self.samples = samples or []
        self.error = error
        self.payloads = []

    def plan(self, payload):
        self.payloads.append(payload)
        if self.error:
            raise self.error
        return {"samples": self.samples, "others": {}, "ms": 1}


def by_unit(plan, state):
    return {state.map.name(o.terr): o.describe(state) for o in plan.orders if o.terr is not None}


# ---------------------------------------------------------------------- translation
def test_every_classic_territory_has_a_dipnet_name(gmap):
    assert DipNetMap.supports(gmap)
    dm = DipNetMap(gmap)
    assert len(set(dm.code_of.values())) == len(gmap.terr) == 81
    assert dm.code(gmap.find("Bulgaria (North Coast)")) == "BUL/EC"
    assert dm.power_of[COUNTRIES["Austria"]] == "AUSTRIA"


@pytest.mark.parametrize("country", list(COUNTRIES))
def test_every_legal_order_round_trips(gmap, game_json, country):
    s = make_state(gmap, game_json, country)
    dm = DipNetMap(gmap)
    for u in s.my_units:
        opts = unit_options(s, u)
        for o in opts:
            text = to_dipnet(dm, s, o)
            assert text and parse(text), o
            assert match(dm, text, opts) == o, text
            assert unit_of(dm, s, text) == u


def test_midgame_orders_including_coasts_and_convoys(gmap, game_json):
    s = make_state(gmap, game_json, "France", turn=3, turn_text="Autumn, 1902", units=[
        ("France", "Army", "Spain"), ("France", "Fleet", "Mid-Atlantic Ocean"), ("France", "Fleet", "Gascony"),
        ("Russia", "Fleet", "St. Petersburg (South Coast)"), ("Turkey", "Fleet", "Bulgaria (North Coast)")])
    dm = DipNetMap(gmap)
    army = s.unit_at(gmap.find("Spain"))
    fleet = s.unit_at(gmap.find("Mid-Atlantic Ocean"))
    a_opts, f_opts = unit_options(s, army), unit_options(s, fleet)
    convoyed = match(dm, "A SPA - BRE VIA", a_opts)
    assert convoyed and convoyed.via_convoy and gmap.name(convoyed.to) == "Brest"
    convoy = match(dm, "F MAO C A SPA - BRE", f_opts)
    assert convoy and convoy.type == "Convoy"
    to_coast = match(dm, "F MAO - SPA/NC", f_opts)
    assert to_coast and to_coast.to == gmap.find("Spain (North Coast)")
    assert match(dm, "F MAO - SPA/SC", f_opts).to == gmap.find("Spain (South Coast)")
    gas = s.unit_at(gmap.find("Gascony"))
    sup = match(dm, "F GAS S F MAO - SPA", unit_options(s, gas))
    assert sup and sup.type == "Support move" and sup.to == gmap.find("Spain")
    assert to_dipnet(dm, s, sup) == "F GAS S F MAO - SPA"
    assert dm.unit("Fleet", gmap.find("Bulgaria (North Coast)")) == "F BUL/EC"
    assert to_dipnet(dm, s, convoy) == "F MAO C A SPA - BRE"


def test_phase_names():
    assert phase_name(0, "Diplomacy") == "S1901M"
    assert phase_name(1, "Retreats") == "F1901R"
    assert phase_name(1, "Builds") == "W1901A"
    assert phase_name(2, "Retreats") == "S1902R"


def test_game_json_for_the_opening(gmap, game_json, history_json):
    s = make_state(gmap, game_json, "France", history=history_json)
    g = to_game_json(DipNetMap(gmap), s)
    assert [p["name"] for p in g["phases"]] == ["S1901M"]
    st = g["phases"][-1]["state"]
    assert sorted(st["units"]["FRANCE"]) == ["A MAR", "A PAR", "F BRE"]
    assert sorted(st["units"]["RUSSIA"]) == ["A MOS", "A WAR", "F SEV", "F STP/SC"]
    assert sorted(st["centers"]["ENGLAND"]) == ["EDI", "LON", "LVP"]
    assert sorted(st["homes"]["TURKEY"]) == ["ANK", "CON", "SMY"]


def test_game_json_includes_the_last_movement_phase(gmap, game_json):
    history = {"phases": [
        {"turn": 0, "phase": "Diplomacy", "turnText": "Spring, 1901",
         "units": [{"countryID": 2, "type": "Army", "terrID": gmap.find("Paris"), "retreating": False},
                   {"countryID": 2, "type": "Army", "terrID": gmap.find("Marseilles"), "retreating": False}],
         "centers": [{"terrID": gmap.find("Paris"), "countryID": 2}],
         "orders": [{"countryID": 2, "terrID": gmap.find("Paris"), "unitType": "Army", "type": "Move",
                     "toTerrID": gmap.find("Burgundy"), "fromTerrID": None, "viaConvoy": False},
                    {"countryID": 2, "terrID": gmap.find("Marseilles"), "unitType": "Army", "type": "Support move",
                     "toTerrID": gmap.find("Burgundy"), "fromTerrID": gmap.find("Paris"), "viaConvoy": False}]},
        {"turn": 1, "phase": "Diplomacy", "turnText": "Autumn, 1901", "units": [], "centers": [], "orders": []}]}
    s = make_state(gmap, game_json, "France", turn=1, turn_text="Autumn, 1901", history=history)
    g = to_game_json(DipNetMap(gmap), s)
    assert [p["name"] for p in g["phases"]] == ["S1901M", "F1901M"]
    assert g["phases"][0]["orders"]["FRANCE"] == ["A PAR - BUR", "A MAR S A PAR - BUR"]


def test_retreats_are_listed_for_dislodged_units(gmap, game_json):
    s = make_state(gmap, game_json, "Austria", phase="Retreats", turn=2, turn_text="Spring, 1902", units=[
        ("Austria", "Army", "Vienna", True), ("Italy", "Army", "Vienna"), ("Russia", "Army", "Galicia")])
    st = to_game_json(DipNetMap(gmap), s)["phases"][-1]["state"]
    assert st["units"]["AUSTRIA"] == ["*A VIE"]
    expected = sorted(DipNetMap(gmap).code(o.to) for o in retreat_options(s, s.my_retreating_units[0])
                      if o.type == "Retreat")
    assert sorted(st["retreats"]["AUSTRIA"]["A VIE"]) == expected and "GAL" not in expected


# ---------------------------------------------------------------------- the planner
def test_plays_the_networks_orders(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    client = FakeClient([{"orders": ["F BRE - MAO", "A PAR - BUR", "A MAR S A PAR - BUR"], "logprob": -0.5}])
    plan = PolicyPlanner(s, Relations(), client).plan()
    assert by_unit(plan, s) == {"Brest": "F Brest -> Mid-Atlantic Ocean", "Paris": "A Paris -> Burgundy",
                                "Marseilles": "A Marseilles supports Paris -> Burgundy"}
    assert plan.wanted == {gmap.find("Mid-Atlantic Ocean"), gmap.find("Burgundy")}
    assert client.payloads[0]["power"] == "FRANCE"


def allowed_for(payload, loc):
    return sorted(a for a in payload["allowed"] if a.split()[1].split("/")[0] == loc)


def test_promises_are_the_only_orders_allowed(gmap, game_json):
    """The obedient persona's agreements arrive as promised orders: the network may only play those."""
    s = make_state(gmap, game_json, "France")
    rel = Relations(promised_orders=[PromisedOrder(COUNTRIES["England"], gmap.find("Paris"), "move",
                                                   gmap.find("Picardy"))],
                    promised_supports=[(COUNTRIES["Germany"], gmap.find("Munich"), gmap.find("Burgundy"))])
    client = FakeClient([{"orders": ["F BRE - MAO", "A PAR - PIC", "A MAR S A MUN - BUR"], "logprob": -0.5}])
    plan = PolicyPlanner(s, rel, client).plan()
    p = client.payloads[0]
    assert allowed_for(p, "PAR") == ["A PAR - PIC"]
    assert allowed_for(p, "MAR") == ["A MAR S A MUN - BUR"]
    assert len(allowed_for(p, "BRE")) > 3
    orders = by_unit(plan, s)
    assert orders["Paris"] == "A Paris -> Picardy"
    assert orders["Marseilles"] == "A Marseilles supports Munich -> Burgundy"


def test_pacts_remove_orders(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    rel = Relations(peace={COUNTRIES["Germany"]}, dmz={gmap.find("Burgundy")})
    client = FakeClient([{"orders": ["F BRE - MAO", "A PAR - PIC", "A MAR - SPA"], "logprob": -0.5}])
    PolicyPlanner(s, rel, client).plan()
    allowed = client.payloads[0]["allowed"]
    assert "A PAR - BUR" not in allowed and "A MAR - BUR" not in allowed      # the DMZ
    assert "A MAR S A PAR - BUR" in allowed      # supporting a move into it isn't entering it
    assert "A PAR - PIC" in allowed and "A PAR H" in allowed


def test_a_unit_in_a_dmz_must_leave(gmap, game_json):
    s = make_state(gmap, game_json, "Germany", turn=1, turn_text="Autumn, 1901", units=[
        ("Germany", "Army", "Burgundy"), ("France", "Army", "Paris"), ("France", "Army", "Marseilles")])
    rel = Relations(dmz={gmap.find("Burgundy")}, peace={COUNTRIES["France"]})
    client = FakeClient([{"orders": ["A BUR - RUH"], "logprob": -0.5}])
    PolicyPlanner(s, rel, client).plan()
    allowed = client.payloads[0]["allowed"]
    assert allowed and all(" - " in a for a in allowed)                      # no hold, support or convoy
    assert not {"A BUR - PAR", "A BUR - MAR"} & set(allowed)                 # and not into a friend's centre


def test_an_offered_support_tips_the_choice(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    rel = Relations(offered_supports=[(COUNTRIES["Germany"], gmap.find("Paris"), gmap.find("Burgundy"))])
    client = FakeClient([{"orders": ["F BRE - MAO", "A PAR - PIC", "A MAR - SPA"], "logprob": -1.0},
                         {"orders": ["F BRE - MAO", "A PAR - BUR", "A MAR - SPA"], "logprob": -1.6}])
    plan = PolicyPlanner(s, rel, client, settings=PolicySettings(offered_support_bonus=1.0)).plan()
    assert by_unit(plan, s)["Paris"] == "A Paris -> Burgundy"


def test_an_order_outside_the_allowed_list_is_an_error(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    client = FakeClient([{"orders": ["F BRE - MAO", "A PAR - MUN", "A MAR - SPA"], "logprob": -0.5}])
    with pytest.raises(PolicyError, match="A PAR - MUN"):
        PolicyPlanner(s, Relations(), client).plan()


def test_a_missing_order_is_an_error(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    client = FakeClient([{"orders": ["F BRE - MAO", "A PAR - BUR"], "logprob": -0.5}])
    with pytest.raises(PolicyError, match="Marseilles"):
        PolicyPlanner(s, Relations(), client).plan()


def test_service_errors_are_raised_not_papered_over(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    with pytest.raises(PolicyError, match="down"):
        PolicyPlanner(s, Relations(), FakeClient(error=PolicyError("down"))).plan()


def test_the_configured_planner_is_used(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    assert isinstance(make_planner("heuristic", s, Relations(), 1), Planner)
    assert isinstance(make_planner("policy", s, Relations(), 1, FakeClient()), PolicyPlanner)
    with pytest.raises(PolicyError, match="no policy service"):
        make_planner("policy", s, Relations(), 1, None)
    with pytest.raises(ValueError):
        make_planner("clever", s, Relations(), 1)


def test_other_maps_are_an_error_for_the_policy_planner(gmap, game_json, monkeypatch):
    s = make_state(gmap, game_json, "France")
    monkeypatch.setattr(s.map, "variant_name", "World")
    with pytest.raises(PolicyError, match="Classic"):
        PolicyPlanner(s, Relations(), FakeClient()).plan()


def test_builds_fill_unused_builds_with_waits(gmap, game_json):
    s = make_state(gmap, game_json, "France", phase="Builds", turn=1, turn_text="Autumn, 1901",
                   units=[("France", "Army", "Spain")],
                   owners={"Paris": "France", "Brest": "France", "Marseilles": "France", "Spain": "France"},
                   slots=[{"type": "Build Army"}] * 3)
    client = FakeClient([{"orders": ["A PAR B", "F BRE B"], "logprob": -0.5}])
    plan = PolicyPlanner(s, Relations(), client).plan()
    assert [o.type for o in plan.orders] == ["Build Army", "Build Fleet", "Wait"]
    st = client.payloads[0]["game"]["phases"][-1]["state"]
    assert st["builds"]["FRANCE"]["count"] == 3 and sorted(st["builds"]["FRANCE"]["homes"]) == ["BRE", "MAR", "PAR"]


def test_retreats(gmap, game_json):
    s = make_state(gmap, game_json, "Austria", phase="Retreats", turn=2, turn_text="Spring, 1902", units=[
        ("Austria", "Army", "Vienna", True), ("Italy", "Army", "Vienna"),
        ("Austria", "Army", "Budapest", True), ("Russia", "Army", "Budapest")])
    client = FakeClient([{"orders": ["A VIE R GAL", "A BUD D"], "logprob": -0.5}])
    plan = PolicyPlanner(s, Relations(), client).plan()
    assert sorted(o.describe(s) for o in plan.orders) == ["A Budapest disbands", "A Vienna retreats to Galicia"]
    assert "A VIE R BOH" in client.payloads[0]["allowed"] and "A VIE D" in client.payloads[0]["allowed"]


def test_destroying_too_few_is_an_error(gmap, game_json):
    s = make_state(gmap, game_json, "Italy", phase="Builds", turn=3, turn_text="Autumn, 1902",
                   units=[("Italy", "Army", "Venice"), ("Italy", "Army", "Rome"), ("Italy", "Fleet", "Naples")],
                   owners={"Venice": "Italy", "Rome": "Italy", "Naples": "Italy"},
                   slots=[{"type": "Destroy"}, {"type": "Destroy"}])
    with pytest.raises(PolicyError, match="destroy"):
        PolicyPlanner(s, Relations(), FakeClient([{"orders": ["A VEN D"], "logprob": -0.1}])).plan()


def test_planner_configuration(tmp_path, monkeypatch):
    from diplobot.config import Config
    monkeypatch.delenv("DIPLOBOT_PLANNER", raising=False)
    p = tmp_path / "c.toml"
    p.write_text('planner = "heuristic"\n[[bots]]\nname = "a"\napi_key = "k"\n'
                 '[[bots]]\nname = "b"\napi_key = "k"\nplanner = "policy"\n')
    cfg = Config.load(p)
    assert [b.resolved_planner(cfg.planner) for b in cfg.bots] == ["heuristic", "policy"]
    monkeypatch.setenv("DIPLOBOT_PLANNER", "policy")
    assert Config.load(p).planner == "policy"
    monkeypatch.delenv("DIPLOBOT_PLANNER")
    p.write_text('planner = "clever"\n')
    with pytest.raises(ValueError):
        Config.load(p)


# ---------------------------------------------------------------------- orders and goals from players (obedient)
def test_a_leave_order_allows_only_moves_out_avoiding_what_was_named(gmap, game_json):
    s = make_state(gmap, game_json, "Austria", turn=1, turn_text="Autumn, 1901", units=[
        ("Austria", "Army", "Serbia"), ("Austria", "Army", "Vienna"), ("Austria", "Fleet", "Trieste")])
    balkans = (gmap.find("Bulgaria"), gmap.find("Greece"), gmap.find("Albania"), gmap.find("Rumania"))
    rel = Relations(promised_orders=[PromisedOrder(COUNTRIES["Turkey"], gmap.find("Serbia"), "leave",
                                                   avoid=balkans)])
    client = FakeClient([{"orders": ["A SER - BUD", "A VIE H", "F TRI H"], "logprob": -0.5}])
    plan = PolicyPlanner(s, rel, client).plan()
    assert sorted(allowed_for(client.payloads[0], "SER")) == ["A SER - BUD", "A SER - TRI"]
    assert not plan.broken


def test_defend_keeps_the_defender_in_place(gmap, game_json):
    s = make_state(gmap, game_json, "Germany")
    rel = Relations(defend={gmap.find("Munich")})
    client = FakeClient([{"orders": ["A MUN H", "A BER - KIE", "F KIE - DEN"], "logprob": -0.5}])
    PolicyPlanner(s, rel, client).plan()
    mun = allowed_for(client.payloads[0], "MUN")
    assert "A MUN H" in mun and not any(" - " in a and " S " not in a for a in mun)
    assert client.payloads[0]["samples"] == PolicySettings().goal_samples and client.payloads[0]["top_p"] == 1.0


def test_attack_only_spares_everyone_else(gmap, game_json):
    s = make_state(gmap, game_json, "Austria")
    rel = Relations(attack={COUNTRIES["Italy"]}, exclusive=True)
    client = FakeClient([{"orders": ["A VIE - TYR", "A BUD - SER", "F TRI - VEN"], "logprob": -0.5}])
    PolicyPlanner(s, rel, client).plan()
    allowed = client.payloads[0]["allowed"]
    assert "F TRI - VEN" in allowed                     # Italy: fair game
    assert "A BUD - RUM" in allowed                     # neutral: not anyone's centre
    rel = Relations(attack={COUNTRIES["Italy"]}, exclusive=True)
    s2 = make_state(gmap, game_json, "Austria", turn=1, turn_text="Autumn, 1901", units=[
        ("Austria", "Army", "Galicia"), ("Russia", "Army", "Warsaw"), ("Italy", "Army", "Tyrolia")])
    client = FakeClient([{"orders": ["A GAL H"], "logprob": -0.5}])
    PolicyPlanner(s2, rel, client).plan()
    assert "A GAL - WAR" not in client.payloads[0]["allowed"]   # Russia is spared, though not trusted


def test_attack_and_take_goals_choose_among_samples(gmap, game_json):
    s = make_state(gmap, game_json, "Austria")
    samples = [{"orders": ["A VIE - GAL", "A BUD - SER", "F TRI - ALB"], "logprob": -0.5},
               {"orders": ["A VIE - TYR", "A BUD - SER", "F TRI - VEN"], "logprob": -1.8}]
    plan = PolicyPlanner(s, Relations(attack={COUNTRIES["Italy"]}), FakeClient(samples)).plan()
    assert by_unit(plan, s)["Trieste"] == "F Trieste -> Venice"
    plan = PolicyPlanner(s, Relations(), FakeClient(samples)).plan()
    assert by_unit(plan, s)["Trieste"] == "F Trieste -> Albania"
    plan = PolicyPlanner(s, Relations(take={gmap.find("Tyrolia")}), FakeClient(samples)).plan()
    assert by_unit(plan, s)["Vienna"] == "A Vienna -> Tyrolia"


def test_the_seed_goes_to_the_service(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    client = FakeClient([{"orders": ["F BRE - MAO", "A PAR - BUR", "A MAR S A PAR - BUR"], "logprob": -0.5}])
    make_planner("policy", s, Relations(), 12345, client).plan()
    assert client.payloads[0]["seed"] == 12345
