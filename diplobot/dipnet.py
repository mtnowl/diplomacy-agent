"""Translation between webDiplomacy's Classic map and the DipNet notation the policy network speaks.

The policy network (policy/server.py, Meta's no-press Diplodocus model) reads a game in the JSON format of its own
engine, dipcc, and writes orders like "A PAR - BUR", "F MAO C A SPA - BRE", "A MAR S A PAR - BUR", "A VIE R GAL",
"F STP/NC B". This module turns a GameState into that JSON and turns DipNet orders back into diplobot Orders, always
by picking the matching order from orders.py's generators, so whatever the network says, the bot only ever submits
orders it knows the server accepts.

Only the Classic map has DipNet names; other variants use the heuristic planner.
"""
from __future__ import annotations

from dataclasses import dataclass

from .mapdata import GameMap
from .orders import Order, build_count, build_sites, retreat_options
from .state import GameState, Unit

# webDiplomacy territory name -> DipNet location. webDiplomacy calls Bulgaria's Black Sea coast its North Coast;
# DipNet calls it the East Coast.
CODES = {
    "Clyde": "CLY", "Edinburgh": "EDI", "Liverpool": "LVP", "Yorkshire": "YOR", "Wales": "WAL", "London": "LON",
    "Portugal": "POR", "Spain": "SPA", "North Africa": "NAF", "Tunis": "TUN", "Naples": "NAP", "Rome": "ROM",
    "Tuscany": "TUS", "Piedmont": "PIE", "Venice": "VEN", "Apulia": "APU", "Greece": "GRE", "Albania": "ALB",
    "Serbia": "SER", "Bulgaria": "BUL", "Rumania": "RUM", "Constantinople": "CON", "Smyrna": "SMY", "Ankara": "ANK",
    "Armenia": "ARM", "Syria": "SYR", "Sevastopol": "SEV", "Ukraine": "UKR", "Warsaw": "WAR", "Livonia": "LVN",
    "Moscow": "MOS", "St. Petersburg": "STP", "Finland": "FIN", "Sweden": "SWE", "Norway": "NWY", "Denmark": "DEN",
    "Kiel": "KIE", "Berlin": "BER", "Prussia": "PRU", "Silesia": "SIL", "Munich": "MUN", "Ruhr": "RUH",
    "Holland": "HOL", "Belgium": "BEL", "Picardy": "PIC", "Brest": "BRE", "Paris": "PAR", "Burgundy": "BUR",
    "Marseilles": "MAR", "Gascony": "GAS", "Barents Sea": "BAR", "Norwegian Sea": "NWG", "North Sea": "NTH",
    "Skagerrack": "SKA", "Heligoland Bight": "HEL", "Baltic Sea": "BAL", "Gulf of Bothnia": "BOT",
    "North Atlantic Ocean": "NAO", "Irish Sea": "IRI", "English Channel": "ENG", "Mid-Atlantic Ocean": "MAO",
    "Western Mediterranean": "WES", "Gulf of Lyons": "LYO", "Tyrrhenian Sea": "TYS", "Ionian Sea": "ION",
    "Adriatic Sea": "ADR", "Aegean Sea": "AEG", "Eastern Mediterranean": "EAS", "Black Sea": "BLA",
    "Tyrolia": "TYR", "Bohemia": "BOH", "Vienna": "VIE", "Trieste": "TRI", "Budapest": "BUD", "Galicia": "GAL",
    "Spain (North Coast)": "SPA/NC", "Spain (South Coast)": "SPA/SC", "St. Petersburg (North Coast)": "STP/NC",
    "St. Petersburg (South Coast)": "STP/SC", "Bulgaria (North Coast)": "BUL/EC", "Bulgaria (South Coast)": "BUL/SC",
}

POWERS = ("AUSTRIA", "ENGLAND", "FRANCE", "GERMANY", "ITALY", "RUSSIA", "TURKEY")


class DipNetMap:
    """Location and power names both ways for one GameMap."""

    def __init__(self, gmap: GameMap):
        self.map = gmap
        self.code_of: dict[int, str] = {}
        for t in gmap.terr.values():
            if t.name in CODES:
                self.code_of[t.id] = CODES[t.name]
        self.tid_of = {c: t for t, c in self.code_of.items()}
        self.power_of = {cid: name.upper() for cid, name in gmap.countries.items()}
        self.country_of = {p: c for c, p in self.power_of.items()}

    @staticmethod
    def supports(gmap: GameMap) -> bool:
        """Whether the network can play this map: Classic, with every territory and country known."""
        return (gmap.variant_name == "Classic" and all(t.name in CODES for t in gmap.terr.values())
                and sorted(n.upper() for n in gmap.countries.values()) == sorted(POWERS))

    def code(self, tid: int) -> str:
        return self.code_of[tid]

    def parent_code(self, tid: int) -> str:
        return self.code_of[self.map.parent(tid)]

    def unit(self, unit_type: str, tid: int) -> str:
        return f"{'A' if unit_type == 'Army' else 'F'} {self.code(tid)}"


# ---------------------------------------------------------------------- orders: diplobot -> DipNet
def order_text(dm: DipNetMap, kind: str, unit_type: str | None, terr: int | None, to: int | None = None,
               frm: int | None = None, via_convoy: bool = False, unit_type_at=None) -> str | None:
    """One order in DipNet notation. `unit_type_at(parent id)` gives the type of a supported or convoyed unit."""
    if kind in ("Build Army", "Build Fleet"):
        return f"{'A' if kind == 'Build Army' else 'F'} {dm.code(to or terr)} B"
    if kind == "Destroy":
        return f"{'A' if unit_type == 'Army' else 'F'} {dm.parent_code(to or terr)} D" if unit_type else None
    if kind == "Wait" or terr is None or unit_type is None:
        return None
    me = dm.unit(unit_type, terr)
    if kind == "Hold":
        return f"{me} H"
    if kind == "Move":
        return f"{me} - {dm.code(to)}" + (" VIA" if via_convoy else "")
    if kind == "Retreat":
        return f"{me} R {dm.code(to)}"
    if kind == "Disband":
        return f"{me} D"
    other = unit_type_at(dm.map.parent(frm if kind in ("Support move", "Convoy") else to)) if unit_type_at else None
    if other is None:
        return None
    if kind == "Support hold":
        return f"{me} S {dm.unit(other, dm.map.parent(to))}"
    if kind == "Support move":
        return f"{me} S {dm.unit(other, dm.map.parent(frm))} - {dm.parent_code(to)}"
    if kind == "Convoy":
        return f"{me} C A {dm.parent_code(frm)} - {dm.parent_code(to)}"
    return None


def to_dipnet(dm: DipNetMap, state: GameState, o: Order) -> str | None:
    def type_at(p: int) -> str | None:
        u = state.unit_at(p)
        return u.type if u else None
    unit_type = o.unit_type
    if o.type == "Destroy" and unit_type is None and o.to is not None:
        u = state.unit_at(o.to)
        unit_type = u.type if u else None
    return order_text(dm, o.type, unit_type, o.terr, o.to, o.frm, o.via_convoy, type_at)


# ---------------------------------------------------------------------- orders: DipNet -> diplobot
@dataclass(frozen=True)
class Parsed:
    kind: str            # H - S C R D B
    unit_type: str       # 'Army' / 'Fleet'
    loc: str             # the ordered unit's location (with coast)
    to: str | None = None
    frm: str | None = None
    via: bool = False


def parse(text: str) -> Parsed | None:
    """'A PAR - BUR', 'A MAR S A PAR - BUR', 'A MAR S A PAR', 'F MAO C A SPA - BRE', 'A SPA - BRE VIA',
    'A VIE R GAL', 'A VIE D', 'F STP/NC B', 'A PAR H'."""
    w = text.split()
    if len(w) < 3 or w[0] not in ("A", "F"):
        return None
    ut = "Army" if w[0] == "A" else "Fleet"
    loc, verb, rest = w[1], w[2], w[3:]
    if verb in ("H", "D", "B") and not rest:
        return Parsed(verb, ut, loc)
    if verb == "-" and rest:
        return Parsed("-", ut, loc, to=rest[0], via=rest[1:] == ["VIA"])
    if verb == "R" and len(rest) == 1:
        return Parsed("R", ut, loc, to=rest[0])
    if verb == "S" and len(rest) in (2, 4) and rest[0] in ("A", "F"):
        if len(rest) == 2:
            return Parsed("S", ut, loc, to=rest[1])
        if rest[2] == "-":
            return Parsed("S", ut, loc, frm=rest[1], to=rest[3])
    if verb == "C" and len(rest) == 4 and rest[0] == "A" and rest[2] == "-":
        return Parsed("C", ut, loc, frm=rest[1], to=rest[3])
    return None


def match(dm: DipNetMap, text: str, options: list[Order]) -> Order | None:
    """The order among `options` (one unit's legal orders, or the phase's build/destroy options) that the DipNet
    order means, or None if there is none."""
    p = parse(text)
    if p is None:
        return None
    m = dm.map

    def tid(code: str | None) -> int | None:
        return dm.tid_of.get(code) if code else None

    def par(code: str | None) -> int | None:
        t = tid(code)
        return m.parent(t) if t is not None else None

    loc = tid(p.loc)
    for o in options:
        if p.kind == "B":
            if o.type == ("Build Army" if p.unit_type == "Army" else "Build Fleet") and o.to == loc:
                return o
            continue
        if p.kind == "D" and o.type == "Destroy":
            if o.to == par(p.loc):
                return o
            continue
        if o.terr is None or loc is None or m.parent(o.terr) != m.parent(loc):
            continue
        if p.kind == "H" and o.type == "Hold":
            return o
        if p.kind == "D" and o.type == "Disband":
            return o
        if p.kind == "R" and o.type == "Retreat" and o.to == tid(p.to):
            return o
        if p.kind == "-" and o.type == "Move" and o.to == tid(p.to) and o.via_convoy == p.via:
            return o
        if p.kind == "S" and p.frm is None and o.type == "Support hold" and o.to == par(p.to):
            return o
        if p.kind == "S" and p.frm and o.type == "Support move" and o.frm == par(p.frm) and o.to == par(p.to):
            return o
        if p.kind == "C" and o.type == "Convoy" and o.frm == par(p.frm) and o.to == par(p.to):
            return o
    return None


# ---------------------------------------------------------------------- the game, as dipcc JSON
def phase_name(turn: int, phase: str) -> str:
    year = 1901 + turn // 2
    if phase == "Builds":
        return f"W{year}A"
    return f"{'S' if turn % 2 == 0 else 'F'}{year}{'R' if phase == 'Retreats' else 'M'}"


def _empty_by_power(value):
    return {p: (value() if callable(value) else value) for p in POWERS}


def current_phase(dm: DipNetMap, s: GameState) -> dict:
    """The phase being played, in dipcc's format."""
    m = s.map
    units = _empty_by_power(list)
    retreats = _empty_by_power(dict)
    for u in s.units:
        p = dm.power_of[u.country]
        label = dm.unit(u.type, u.terr)
        if u.retreating:
            units[p].append("*" + label)
            retreats[p][label] = [dm.code(o.to) for o in retreat_options(s, u) if o.type == "Retreat"]
        else:
            units[p].append(label)
    centers = _empty_by_power(list)
    for t, c in s.sc_owner.items():
        if c in dm.power_of:
            centers[dm.power_of[c]].append(dm.code(t))
    homes = {dm.power_of[c]: [dm.code(t) for t in m.home_centers(c)] for c in dm.power_of}
    builds = _empty_by_power(lambda: {"count": 0, "homes": []})
    if s.phase == "Builds":
        for c, p in dm.power_of.items():
            n = build_count(s) if c == s.me else s.sc_count(c) - len(s.units_of(c))
            sites = []
            if n > 0:
                sites = [dm.code(t) for t in m.home_centers(c)
                         if s.sc_owner.get(t) == c and s.unit_at(t, include_retreating=True) is None]
                n = min(n, len(sites)) if c != s.me else n
            builds[p] = {"count": n, "homes": sites}
    name = phase_name(s.turn, s.phase)
    return {"name": name, "orders": {}, "results": {}, "messages": [], "logs": [],
            "state": {"name": name, "units": units, "retreats": retreats, "centers": centers, "homes": homes,
                      "builds": builds}}


def history_phase(dm: DipNetMap, s: GameState, ph: dict) -> dict | None:
    """An adjudicated movement phase from history.json, with its orders, so the network sees what was played last."""
    m = s.map
    units = _empty_by_power(list)
    type_at: dict[int, str] = {}
    for u in ph.get("units") or []:
        if u.get("retreating") or u["countryID"] not in dm.power_of:
            continue
        units[dm.power_of[u["countryID"]]].append(dm.unit(u["type"], u["terrID"]))
        type_at[m.parent(u["terrID"])] = u["type"]
    centers = _empty_by_power(list)
    for c in ph.get("centers") or []:
        t = m.parent(c["terrID"])
        if m.terr[t].supply and c["countryID"] in dm.power_of:
            centers[dm.power_of[c["countryID"]]].append(dm.code(t))
    orders = _empty_by_power(list)
    for o in ph.get("orders") or []:
        if o.get("countryID") not in dm.power_of or o.get("terrID") is None:
            continue
        ut = o.get("unitType") or type_at.get(m.parent(o["terrID"]))
        text = order_text(dm, o["type"], ut, o["terrID"], o.get("toTerrID"), o.get("fromTerrID"),
                          bool(o.get("viaConvoy")), type_at.get)
        if text:
            orders[dm.power_of[o["countryID"]]].append(text)
    name = phase_name(int(ph["turn"]), "Diplomacy")
    homes = {dm.power_of[c]: [dm.code(t) for t in m.home_centers(c)] for c in dm.power_of}
    return {"name": name, "orders": orders, "results": {}, "messages": [], "logs": [],
            "state": {"name": name, "units": units, "retreats": _empty_by_power(dict), "centers": centers,
                      "homes": homes, "builds": _empty_by_power(lambda: {"count": 0, "homes": []})}}


def game_json(dm: DipNetMap, s: GameState) -> dict:
    """The game as dipcc reads it: the last movement phase (when there is one) and the phase being played."""
    phases = []
    last = s.last_movement_phase()
    if last:
        prev = history_phase(dm, s, last)
        if prev and prev["name"] != phase_name(s.turn, s.phase):
            phases.append(prev)
    phases.append(current_phase(dm, s))
    return {"id": f"webdip-{s.game_id}", "map": "standard", "is_full_press": False, "phases": phases,
            "scoring_system": 0, "metadata": {}}


def unit_of(dm: DipNetMap, s: GameState, text: str) -> Unit | None:
    """Our unit a DipNet order is for."""
    p = parse(text)
    if p is None or p.loc not in dm.tid_of:
        return None
    parent = s.map.parent(dm.tid_of[p.loc])
    return next((u for u in s.units if u.country == s.me and s.map.parent(u.terr) == parent
                 and (u.retreating or s.phase != "Retreats")), None)
