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
    # other spellings players use
    "lpl": "Liverpool", "liv": "Livonia", "lvo": "Livonia", "tyl": "Tyrolia", "nat": "North Atlantic Ocean",
    "eme": "Eastern Mediterranean", "romania": "Rumania", "sebastopol": "Sevastopol", "skag": "Skagerrack",
    "st pete": "St. Petersburg", "channel": "English Channel", "the channel": "English Channel",
    "mid-atlantic": "Mid-Atlantic Ocean", "north atlantic": "North Atlantic Ocean",
    "western med": "Western Mediterranean",
    "west med": "Western Mediterranean", "eastern med": "Eastern Mediterranean", "east med": "Eastern Mediterranean",
    "gulf of lyon": "Gulf of Lyons", "lyon": "Gulf of Lyons", "adriatic": "Adriatic Sea", "aegean": "Aegean Sea",
    "ionian": "Ionian Sea", "baltic": "Baltic Sea", "barents": "Barents Sea", "tyrrhenian": "Tyrrhenian Sea",
    "bothnia": "Gulf of Bothnia", "heligoland": "Heligoland Bight", "helgoland": "Heligoland Bight",
}

# Abbreviations that are also everyday words in negotiation ("go to war", "are you a bot?", "thanks bud"). In free
# text they only count as territories in an order-like context: "A War", "F Bot", "Mos - War".
EVERYDAY_WORDS = {"war", "bot", "bud"}

# a coast after a territory: "StP(sc)", "Spa/nc", "Bul EC", "spain north coast"
_COAST_AFTER = re.compile(r"\s*[/(]?\s*(north|south|east|west|n|s|e|w)\s*c(?:oast)?\b\)?", re.I)
# order letters and words as players write them: "Mar S Par - Bur", "Eng C Pic - Bel", "Par H"
_ORDER_WORDS = {"s": "supports", "sup": "supports", "supp": "supports", "c": "convoys", "h": "holds"}
_ORDER_WORD = re.compile(r"(?<![\w'])(supp?|[sch])(?![\w'])", re.I)
# what puts an abbreviation that is also a country ("eng") on the map: "to eng", "F Eng", "Bre - Eng", "eng c ..."
_PLACE_BEFORE = re.compile(r"(?:(?<![A-Za-z])(?:[AF]|to|into|in|of|from|through|via|enter|across)|[-–>→])\s*$", re.I)
_PLACE_AFTER = re.compile(r"^\s*(?:[-–>→]|(?:[sch]|supp?|holds?|supports?|convoys?)(?![\w']))", re.I)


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
        self._abbrevs: dict[str, int] = {}          # lower-case abbreviation or alias as written -> territory
        self._short: dict[int, str] = {}            # territory -> the abbreviation we write (the first listed)
        if self.variant_name == "Classic":
            for abbr, full in CLASSIC_ABBREVIATIONS.items():
                tid = self._names.get(_norm(full))
                if tid is not None and _norm(abbr) not in self._names:
                    self._names[_norm(abbr)] = tid
                    self._abbrevs[abbr] = tid
                    if len(abbr) == 3 and abbr.isalpha():
                        self._short.setdefault(tid, abbr)
        # "Eng", "Fra", "Tur": the first three letters of a country's name, when no other country shares them
        prefixes = [_norm(n)[:3] for n in self.countries.values()]
        self.country_abbrevs: dict[str, int] = {_norm(n)[:3]: cid for cid, n in self.countries.items()
                                                if prefixes.count(_norm(n)[:3]) == 1}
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
        return self.country_abbrevs.get(n)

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
                # Bulgaria's east coast ("Bul EC", on the Black Sea) is its North Coast in webDiplomacy
                for d in (direction, "north") if direction == "east" else (direction,):
                    for child in self.children(base):
                        if f"({d} coast)" in self.terr[child].name.lower():
                            return child
        return None

    def abbreviation(self, tid: int) -> str:
        """How we write a territory: "Par", seas in capitals ("MAO", "ENG": not England), coasts "StP/sc", "Bul/ec".
        The full name on maps without standard abbreviations."""
        t, parent = self.terr[tid], self.terr[self.parent(tid)]
        short = self._short.get(parent.id)
        if short is None:
            return t.name
        short = "StP" if short == "stp" else short.upper() if parent.type == "Sea" else short.capitalize()
        coast = re.search(r"\((north|south|east|west) coast\)", t.name.lower()) if t.is_child else None
        if coast:
            # Bulgaria's North Coast in webDiplomacy is the east coast players write as "Bul/ec"
            letter = "e" if short == "Bul" and coast.group(1) == "north" else coast.group(1)[0]
            short += f"/{letter}c"
        return short

    def abbreviate(self, text: str) -> str:
        """The text with every territory written as its abbreviation ("A Paris -> Picardy" becomes "A Par -> Pic");
        what is already abbreviated stays as written."""
        out, last = [], 0
        for start, end, tid, is_abbr in self.mentions(text):
            if is_abbr and end - start <= 4:
                continue
            before = text[last:start]
            if not is_abbr or "channel" in text[start:end].lower():
                before = re.sub(r"\b[Tt]he\s+$", "", before)     # "the North Sea" -> "NTH", as players write it
            out += [before, self.abbreviation(tid)]
            last = end
        return "".join(out) + text[last:]

    def abbreviation_list(self) -> list[tuple[str, str]]:
        """The three- and four-letter abbreviations players write for this map, with the territory each stands for."""
        return sorted((a, self.name(t)) for a, t in self._abbrevs.items() if len(a) <= 4 and a.isalpha())

    # ------------------------------------------------------------------ territories in free text
    def mentions(self, text: str) -> list[tuple[int, int, int, bool]]:
        """Territories named or abbreviated in the text, as (start, end, territory, is_abbreviation), in order.

        Where names overlap the longest wins ("Spain (North Coast)" over "Spain"). Abbreviations that are everyday
        words only count in an order-like context (see EVERYDAY_WORDS).
        """
        lowered = text.lower()
        found: list[tuple[int, int, int, bool]] = []
        candidates = [(t.name.lower(), t.id, False) for t in self.terr.values()]
        candidates += [(a, tid, True) for a, tid in self._abbrevs.items()]
        for name, tid, is_abbr in candidates:
            for mm in re.finditer(r"(?<![a-z])" + re.escape(name) + r"(?![a-z])", lowered):
                if is_abbr and name in EVERYDAY_WORDS and not self._order_context(text, mm.start(), mm.end()):
                    continue
                found.append((mm.start(), mm.end(), tid, is_abbr))
        found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        out, last_end = [], -1
        for hit in found:
            if hit[0] >= last_end:
                out.append(hit)
                last_end = hit[1]
        return out

    def _order_context(self, text: str, start: int, end: int) -> bool:
        before, after = text[:start], text[end:]
        if re.search(r"(?:^|[^A-Za-z])(?:A|F|[Aa]rmy|[Ff]leet)\s+$", before):
            return True
        arrow = r"\s*(?:->|=>|-|–|→)\s*"
        prev = re.search(r"([A-Za-z.]+(?:\s*[/(]?\s*[nsew]c\)?)?)" + arrow + "$", before)   # "Mos -", "StP(sc) -"
        nxt = re.match(arrow + r"([A-Za-z.]+)", after)
        return bool(prev and self.find(prev.group(1))) or bool(nxt and self.find(nxt.group(1)))

    def expand_abbreviations(self, text: str) -> str:
        """The text with the full name after each abbreviation, for a language model to read: territories
        ("give me rum (Rumania)"), coasts ("StP(sc) (St. Petersburg (South Coast))"), countries ("AUS (Austria)") and
        order letters ("mar (Marseilles) s (supports) par (Paris)-bur (Burgundy)")."""
        notes: list[tuple[int, str]] = []
        taken: list[tuple[int, int]] = []
        hits = self.mentions(text)
        starts = {st for st, _, _, _ in hits}
        ends: set[int] = set()
        for start, end, tid, is_abbr in hits:
            taken.append((start, end))
            coast = _COAST_AFTER.match(text, end)
            child = self.find(f"{self.name(tid)} {coast.group(1)} coast") if coast else None
            if child is not None and not self.terr[tid].is_child and self.terr[child].is_child:
                taken.append((end, coast.end()))
                notes.append((coast.end(), self.name(child)))
                ends.add(coast.end())
            else:
                ends.add(end)
                if not is_abbr:
                    continue
                name = self.name(tid)
                country = self.country_abbrevs.get(text[start:end].lower())
                if country is not None and not (_PLACE_BEFORE.search(text[:start]) or _PLACE_AFTER.match(text[end:])):
                    name = f"{self.country_name(country)} or {name}"
                notes.append((end, name))
        for mm in _ORDER_WORD.finditer(text):
            if any(s <= mm.start() < e for s, e in taken) or len(text[:mm.start()].rstrip()) not in ends:
                continue
            word = mm.group(1).lower()
            rest = text[mm.end():]
            if word == "h":
                if not re.match(r"\s*(?:$|[,;.!?]|\band\b|\bthen\b)", rest, re.I):
                    continue
            else:
                lead = re.match(r"\s*(?:(?:[AF]|army|fleet)\s+)?", rest, re.I)
                if mm.end() + lead.end() not in starts:
                    continue
            taken.append((mm.start(), mm.end()))
            notes.append((mm.end(), _ORDER_WORDS[word]))
        for mm in re.finditer(r"(?<![A-Za-z])([A-Za-z]{3})(?![A-Za-z])", text):
            cid = self.country_abbrevs.get(mm.group(1).lower())
            if cid is not None and not any(s <= mm.start() < e for s, e in taken):
                notes.append((mm.end(), self.country_name(cid)))
        for pos, name in sorted(notes, reverse=True):
            if not text[pos:].lstrip().lower().startswith(f"({name.lower()}"):
                text = f"{text[:pos]} ({name}){text[pos:]}"
        return text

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
