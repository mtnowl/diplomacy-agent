import copy
import json
from pathlib import Path

import pytest

from diplobot.mapdata import GameMap
from diplobot.state import GameState

FIX = Path(__file__).parent / "fixtures"
COUNTRIES = {"England": 1, "France": 2, "Italy": 3, "Germany": 4, "Austria": 5, "Turkey": 6, "Russia": 7}


@pytest.fixture(scope="session")
def variant():
    return json.loads((FIX / "classic_variant.json").read_text())


@pytest.fixture(scope="session")
def gmap(variant):
    return GameMap(variant)


@pytest.fixture
def game_json():
    return json.loads((FIX / "s1901_game.json").read_text())


@pytest.fixture
def history_json():
    return json.loads((FIX / "s1901_history.json").read_text())


def make_state(gmap, game_json, country, phase="Diplomacy", turn=0, turn_text="Spring, 1901", units=None,
               owners=None, slots=None, history=None, extra_territories=None):
    """A GameState for `country` from the S1901 fixture, optionally with a different board."""
    g = copy.deepcopy(game_json)
    g["phase"], g["turn"], g["turnText"] = phase, turn, turn_text
    if units is not None:
        # units: list of (country name, 'Army'/'Fleet', territory name, retreating)
        g["units"] = []
        for i, (c, t, terr, *rest) in enumerate(units):
            g["units"].append({"id": 1000 + i, "countryID": COUNTRIES[c], "type": t,
                               "terrID": gmap.find(terr), "retreating": bool(rest and rest[0])})
    if owners is not None:
        g["territories"] = [{"terrID": gmap.find(t), "ownerCountryID": COUNTRIES[c], "unitID": None,
                             "retreatingUnitID": None, "standoff": False, "occupiedFromTerrID": None}
                            for t, c in owners.items()]
    for t in extra_territories or []:
        g["territories"] = [x for x in g["territories"] if x["terrID"] != t["terrID"]] + [t]
    ctx = {"game": {"gameID": g["gameID"], "turn": turn, "phase": phase, "pressType": "Regular",
                    "processTime": None, "gameOver": "No"},
           "member": {"countryID": COUNTRIES[country]},
           "orders": {"orders": slots or []}}
    return GameState.build(gmap, g, ctx, history)
