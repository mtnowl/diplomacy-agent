"""The map, read from webDiplomacy's variant.json.

Two kinds of adjacency matter, and they mirror the server's own validation (board/orders/diplomacy.php):

* ``coastalBorders`` say where a unit can *move* (or retreat). A fleet on a split coast sits on the child territory
  (e.g. "Spain (North Coast)") and moves along that coast's borders; armies use the parent territory.
* ``borders`` are the de-coasted adjacencies used for *supports*: a unit can support into a territory if it borders
  any coast of it with a border its unit type may cross.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field

# Standard abbreviations for the Classic map, so text like "A Bur - Mun" can be understood.
CLASSIC_ABBREVIATIONS = {
    "cly": "Clyde", "edi": "Edinburgh", "lvp": "Liverpool", "yor": "Yorkshire", "wal": "Wales", "lon": "London",
    "por": "Portugal", "spa": "Spain", "naf": "North Africa", "tun": "Tunis", "nap": "Naples", "rom": "Rome",
    "tus": "Tuscany", "pie": "Piedmont", "ven": "Venice", "apu": "Apulia", "gre": "Greece", "alb": "Albania",
    "ser": "Serbia", "bul": "Bulgaria", "rum": "Rumania", "con": "Constantinople", "smy": "Smyrna", "ank": "Ankara",
    "arm": "Armenia", "syr": "Syria", "sev": "Sevastopol", "ukr": "Ukraine", "war": "Warsaw", "lvn": "Livonia",
    "mos": "Moscow", "stp": "St. Petersburg", "fin": "Finland", "swe": "Sweden", "nwy": "Norway", "den": "Denmark",
    "kie": "Kiel", "ber": "Berlin", "pru": "Prussia", "sil": "Silesia", "mun": "Munich", "ruh": "Ruhr",
    "hol": "Holland", "bel": "Belgium", "pic": "Picardy", "bre": "Brest", "par": "Paris", "bur": "Burgundy",
    "mar": "Marseilles", "gas": "Gascony", "bar": "Barents Sea", "nwg": "Norwegian Sea", "nth": "North Sea",
    "ska": "Skagerrack", "hel": "Heligoland Bight", "bal": "Baltic Sea", "bot": "Gulf of Bothnia",
    "nao": "North Atlantic Ocean", "iri": "Irish Sea", "eng": "English Channel", "mao": "Mid-Atlantic Ocean",
    "wes": "Western Mediterranean", "lyo": "Gulf of Lyons", "tys": "Tyrrhenian Sea", "tyn": "Tyrrhenian Sea",
    "ion": "Ionian Sea", "adr": "Adriatic Sea", "aeg": "Aegean Sea", "eas": "Eastern Mediterranean",
    "bla": "Black Sea", "tyr": "Tyrolia", "boh": "Bohemia", "vie": "Vienna", "tri": "Trieste", "bud": "Budapest",
    "gal": "Galicia", "nrg": "Norwegian Sea", "gob": "Gulf of Bothnia", "wme": "Western Mediterranean",
    "gol": "Gulf of Lyons", "emed": "Eastern Mediterranean", "wmed": "Western Mediterranean",
    "skagerrak": "Skagerrack", "lyons": "Gulf of Lyons", "st petersburg": "St. Petersburg",
    "saint petersburg": "St. Petersburg", "constantinople": "Constantinople", "mid atlantic": "Mid-Atlantic Ocean",
}


@dataclass
class Territory:
    id: int
    name: str
    type: str                # 'Land', 'Coast' or 'Sea'
    supply: bool
    home_country: int | None
    coast: str               # 'No', 'Parent' or 'Child'
    parent_id: int
    borders: dict[int, tuple[bool, bool]] = field(default_factory=dict)          # id -> (army, fleet)
    coastal_borders: dict[int, tuple[bool, bool]] = field(default_factory=dict)  # id -> (army, fleet)

    @property
    def is_child(self) -> bool:
        return self.coast == "Child"


def _norm(text: str) -> str:
    text = text.lower().replace(".", "").replace("-", " ")
    return re.sub(r"\s+", " ", text).strip()


class GameMap:
    def __init__(self, variant: dict):
        self.variant_id: int = variant["variantID"]
        self.variant_name: str = variant["name"]
        self.countries: dict[int, str] = {c["countryID"]: c["name"] for c in variant["countries"]}
        self.sc_target: int = variant.get("supplyCenterTarget", 18)
        self.build_anywhere: bool = bool(variant.get("rules", {}).get("buildAnywhere", False))
        self.terr: dict[int, Territory] = {}
        for t in variant["territories"]:
            self.terr[t["id"]] = Territory(
                id=t["id"], name=t["name"], type=t["type"], supply=bool(t["supply"]),
                home_country=t.get("homeCountryID"), coast=t["coast"], parent_id=t["coastParentID"],
                borders={b["id"]: (bool(b["army"]), bool(b["fleet"])) for b in t.get("borders", [])},
                coastal_borders={b["id"]: (bool(b["army"]), bool(b["fleet"])) for b in t.get("coastalBorders", [])},
            )
        self._children: dict[int, list[int]] = {}
        for t in self.terr.values():
            if t.is_child:
                self._children.setdefault(t.parent_id, []).append(t.id)
        self._names: dict[str, int] = {}
        for t in self.terr.values():
            self._names[_norm(t.name)] = t.id
        if self.variant_name == "Classic":
            for abbr, full in CLASSIC_ABBREVIATIONS.items():
                tid = self._names.get(_norm(full))
                if tid is not None:
                    self._names.setdefault(_norm(abbr), tid)
        self._dist_cache: dict[tuple[str, int], dict[int, int]] = {}

    # ------------------------------------------------------------------ basics
    def parent(self, tid: int) -> int:
        return self.terr[tid].parent_id

    def children(self, tid: int) -> list[int]:
        return list(self._children.get(self.parent(tid), []))

    def name(self, tid: int) -> str:
        return self.terr[tid].name

    def country_name(self, cid: int) -> str:
        return self.countries.get(cid, "GameMaster" if cid == 0 else f"Country {cid}")

    def country_id(self, name: str) -> int | None:
        n = _norm(name)
        for cid, cname in self.countries.items():
            if _norm(cname) == n:
                return cid
        return None

    @property
    def supply_centers(self) -> list[int]:
        return [t.id for t in self.terr.values() if t.supply and not t.is_child]

    def home_centers(self, country_id: int) -> list[int]:
        return [t.id for t in self.terr.values() if t.supply and not t.is_child and t.home_country == country_id]

    def find(self, text: str) -> int | None:
        """Resolve a territory name or standard abbreviation (case/punctuation-insensitive)."""
        n = _norm(text)
        if n in self._names:
            return self._names[n]
        # "Spain NC", "Spain/nc", "stp sc"
        m = re.match(r"^(.*?)[\s/(]*(north|south|east|west|n|s|e|w)\s*c(oast)?\)?$", n)
        if m:
            base = self._names.get(_norm(m.group(1)))
            if base is not None:
                direction = {"n": "north", "s": "south", "e": "east", "w": "west"}[m.group(2)[0]]
                for child in self.children(base):
                    if f"({direction} coast)" in self.terr[child].name.lower():
                        return child
        return None

    # ------------------------------------------------------------------ adjacency
    def move_targets(self, unit_type: str, tid: int) -> list[int]:
        """Territories a unit of this type at tid may move or retreat to (coast-specific IDs for fleets)."""
        idx = 0 if unit_type == "Army" else 1
        return [to for to, passes in self.terr[tid].coastal_borders.items() if passes[idx]]

    def can_support_into(self, unit_type: str, tid: int, target: int) -> bool:
        """Whether a unit at tid could support (i.e. could reach some coast of) target, as the server checks it."""
        idx = 0 if unit_type == "Army" else 1
        target_parent = self.parent(target)
        for to, passes in self.terr[tid].borders.items():
            if passes[idx] and self.parent(to) == target_parent:
                return True
        return False

    def support_reach(self, unit_type: str, tid: int) -> set[int]:
        """Parent IDs a unit at tid could support into."""
        idx = 0 if unit_type == "Army" else 1
        return {self.parent(to) for to, passes in self.terr[tid].borders.items() if passes[idx]}

    def neighbours(self, tid: int) -> set[int]:
        """Parent IDs adjacent to tid by any border, regardless of unit type."""
        p = self.parent(tid)
        out = set()
        for t in [p] + self._children.get(p, []):
            out.update(self.parent(x) for x in self.terr[t].borders)
        out.discard(p)
        return out

    def distances(self, unit_type: str, start: int) -> dict[int, int]:
        """Moves needed for a unit of this type to reach each parent territory (BFS over move borders)."""
        key = (unit_type, start)
        if key in self._dist_cache:
            return self._dist_cache[key]
        dist: dict[int, int] = {}
        seen = {start}
        queue = deque([(start, 0)])
        while queue:
            tid, d = queue.popleft()
            p = self.parent(tid)
            if p not in dist or d < dist[p]:
                dist[p] = d
            for nxt in self.move_targets(unit_type, tid):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, d + 1))
        self._dist_cache[key] = dist
        return dist
