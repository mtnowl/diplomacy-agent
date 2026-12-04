from conftest import COUNTRIES, make_state

from diplobot.orders import (build_count, build_options, build_sites, convoy_routes, destroy_options,
                             retreat_options, unit_options)


def names(gmap, ids):
    return {gmap.name(i) for i in ids}


def test_find_names_and_abbreviations(gmap):
    assert gmap.name(gmap.find("Spain NC")) == "Spain (North Coast)"
    assert gmap.name(gmap.find("stp/sc")) == "St. Petersburg (South Coast)"
    assert gmap.name(gmap.find("bur")) == "Burgundy"
    assert gmap.name(gmap.find("mid-atlantic ocean")) == "Mid-Atlantic Ocean"
    assert gmap.find("Atlantis") is None


def test_move_targets_follow_coasts(gmap):
    assert names(gmap, gmap.move_targets("Army", gmap.find("Paris"))) == {"Picardy", "Brest", "Burgundy", "Gascony"}
    assert names(gmap, gmap.move_targets("Fleet", gmap.find("stp sc"))) == {"Livonia", "Finland", "Gulf of Bothnia"}
    # a fleet in the Mid-Atlantic reaches both Spanish coasts, never the parent
    mao = names(gmap, gmap.move_targets("Fleet", gmap.find("mao")))
    assert {"Spain (North Coast)", "Spain (South Coast)"} <= mao and "Spain" not in mao
    # armies can't go to sea
    assert "English Channel" not in names(gmap, gmap.move_targets("Army", gmap.find("Brest")))


def test_support_reach_is_decoasted(gmap):
    assert gmap.can_support_into("Fleet", gmap.find("Marseilles"), gmap.find("Spain"))
    assert not gmap.can_support_into("Fleet", gmap.find("Marseilles"), gmap.find("Gascony"))
    assert gmap.can_support_into("Fleet", gmap.find("Spain NC"), gmap.find("Gascony"))


def test_opening_options(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    paris = next(u for u in s.my_units if gmap.name(u.terr) == "Paris")
    opts = unit_options(s, paris)
    descs = {o.describe(s) for o in opts}
    assert "A Paris -> Burgundy" in descs
    assert "A Paris supports Marseilles -> Burgundy" in descs
    assert "A Paris supports Brest to hold" in descs
    brest = next(u for u in s.my_units if gmap.name(u.terr) == "Brest")
    assert not any(o.type == "Support hold" and o.to == gmap.find("Paris") for o in unit_options(s, brest))
    assert all(o.type != "Convoy" for o in opts)


def test_api_body_has_every_field(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    for u in s.my_units:
        for o in unit_options(s, u):
            body = o.to_api()
            assert set(body) >= {"type", "terrID", "toTerrID", "fromTerrID", "viaConvoy"}
            assert body["viaConvoy"] in ("Yes", "No")


def test_convoy_routes(gmap, game_json):
    s = make_state(gmap, game_json, "England", units=[
        ("England", "Army", "Wales"), ("England", "Fleet", "English Channel"), ("England", "Fleet", "London")])
    wales = next(u for u in s.my_units if u.type == "Army")
    routes = convoy_routes(s, wales)
    assert names(gmap, routes) == {"Brest", "Picardy", "Belgium"}
    assert routes[gmap.find("Brest")] == (gmap.find("Wales"), gmap.find("English Channel"))
    fleet = next(u for u in s.my_units if gmap.name(u.terr) == "English Channel")
    convoys = [o for o in unit_options(s, fleet) if o.type == "Convoy"]
    assert {gmap.name(o.to) for o in convoys} == {"Brest", "Picardy", "Belgium"}
    moves = [o for o in unit_options(s, wales) if o.via_convoy]
    assert all(o.convoy_path[0] == wales.terr for o in moves)


def test_supporting_a_convoyed_army(gmap, game_json):
    """Any power's fleets can carry the supported army, but not the supporting fleet itself."""
    s = make_state(gmap, game_json, "France", units=[
        ("France", "Army", "Burgundy"), ("France", "Fleet", "North Sea"), ("England", "Army", "Yorkshire")])
    bur, nth = (next(u for u in s.my_units if gmap.name(u.terr) == t) for t in ("Burgundy", "North Sea"))
    sup = [o for o in unit_options(s, bur) if o.type == "Support move" and o.frm == gmap.find("Yorkshire")]
    assert [(gmap.name(o.to), o.convoy_path) for o in sup] == [
        ("Belgium", (gmap.find("Yorkshire"), gmap.find("North Sea")))]
    assert sup[0].describe(s) == "A Burgundy supports Yorkshire -> Belgium (via convoy)"
    assert sup[0].to_api()["convoyPath"] == [gmap.find("Yorkshire"), gmap.find("North Sea")]
    assert not any(o.type == "Support move" and o.frm == gmap.find("Yorkshire") and o.to == gmap.find("Belgium")
                   for o in unit_options(s, nth))
    # with England's fleet carrying it instead, the fleet in the North Sea isn't needed and Burgundy still supports
    s = make_state(gmap, game_json, "France", units=[
        ("France", "Army", "Burgundy"), ("England", "Fleet", "North Sea"), ("England", "Army", "Yorkshire")])
    sup = [o for o in unit_options(s, s.my_units[0]) if o.type == "Support move" and o.frm == gmap.find("Yorkshire")]
    assert [gmap.name(o.to) for o in sup] == ["Belgium"]


def test_retreat_options_exclude_attacker_origin_and_standoffs(gmap, game_json):
    occupied = {"terrID": gmap.find("Burgundy"), "ownerCountryID": 2, "unitID": 1001, "retreatingUnitID": 1000,
                "standoff": False, "occupiedFromTerrID": gmap.find("Munich")}
    standoff = {"terrID": gmap.find("Picardy"), "ownerCountryID": 2, "unitID": None, "retreatingUnitID": None,
                "standoff": True, "occupiedFromTerrID": None}
    s = make_state(gmap, game_json, "France", phase="Retreats", turn=1, turn_text="Autumn, 1901", units=[
        ("France", "Army", "Burgundy", True), ("Germany", "Army", "Burgundy"), ("France", "Army", "Paris"),
        ("Germany", "Army", "Ruhr")], extra_territories=[occupied, standoff])
    unit = s.my_retreating_units[0]
    opts = {o.describe(s) for o in retreat_options(s, unit)}
    assert opts == {"A Burgundy retreats to Gascony", "A Burgundy retreats to Marseilles",
                    "A Burgundy retreats to Belgium", "A Burgundy disbands"}


def test_builds_and_destroys(gmap, game_json):
    slots = [{"id": 1, "type": "Build Army", "terrID": None}, {"id": 2, "type": "Build Army", "terrID": None}]
    s = make_state(gmap, game_json, "Russia", phase="Builds", turn=1, turn_text="Autumn, 1901", slots=slots,
                   units=[("Russia", "Army", "Moscow"), ("Russia", "Fleet", "Rumania")],
                   owners={"Moscow": "Russia", "St. Petersburg": "Russia", "Warsaw": "Russia",
                           "Sevastopol": "Russia", "Rumania": "Russia"})
    assert build_count(s) == 2
    sites = names(gmap, build_sites(s))
    assert sites == {"St. Petersburg", "Warsaw", "Sevastopol"}   # Moscow is occupied, Rumania isn't home
    stp = {o.describe(s) for o in build_options(s, gmap.find("St. Petersburg"))}
    assert stp == {"Build Army in St. Petersburg", "Build Fleet in St. Petersburg (North Coast)",
                   "Build Fleet in St. Petersburg (South Coast)"}
    assert {o.type for o in build_options(s, gmap.find("Warsaw"))} == {"Build Army"}

    destroy_slots = [{"id": 1, "type": "Destroy", "terrID": None}]
    s2 = make_state(gmap, game_json, "Russia", phase="Builds", turn=1, turn_text="Autumn, 1901",
                    slots=destroy_slots, units=[("Russia", "Army", "Moscow"), ("Russia", "Fleet", "Black Sea")],
                    owners={"Moscow": "Russia"})
    assert build_count(s2) == -1
    assert [o.to for o in destroy_options(s2)] == [gmap.find("Moscow")]   # owned land is preferred
