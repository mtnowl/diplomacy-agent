"""What a bot remembers about one game between polls and restarts: agreements, trust, conversations, bookkeeping."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .strategy import PromisedOrder, Relations


@dataclass
class Agreement:
    kind: str                     # 'peace', 'alliance', 'dmz', 'support' (we support them), 'their_support',
    #                               'order' (an order for our unit in frm that they asked for: see action),
    #                               'directive' (a standing goal they set us: see action)
    country: int                  # the other party
    made_turn: int
    expires_turn: int             # last turn it applies to
    territories: list[int] = field(default_factory=list)   # dmz: the zone; 'leave' orders: where not to go;
    #                                                         take/defend directives: the places
    frm: int | None = None        # supports: the supported unit's territory; orders: our unit's territory
    to: int | None = None         # supports and orders: the target (None for a hold)
    phase: str | None = None      # supports apply to one phase only: its phase key, e.g. '4-Diplomacy'
    against: int | None = None    # alliances: the common enemy; attack/avoid directives: the power
    action: str | None = None     # orders: 'move', 'hold', 'leave', 'support' or 'convoy' (None: move if to, else hold);
    #                               directives: 'attack', 'avoid', 'take' or 'defend'
    exclusive: bool = False       # attack directives: attack only that power ("attack Italy only")
    helped: int | None = None     # support/convoy orders: the territory of the unit supported or convoyed
    source: str = ""              # orders and directives: the message they asked in, word for word

    def active(self, turn: int, phase_key: str | None = None) -> bool:
        if turn > self.expires_turn or turn < self.made_turn:
            return False
        if self.phase is not None and phase_key is not None and self.phase != phase_key:
            return False
        return True


def offer_keys(kind: str, territories: list[int] | None = None, against: int | None = None) -> list[str]:
    """How GameMemory.offers records a proposal: one key per thing offered."""
    if kind == "dmz":
        return [f"dmz:{t}" for t in territories or []]
    if kind == "alliance":
        return [f"alliance:{against}"]
    return [kind]


@dataclass
class GameMemory:
    game_id: int
    country: int
    agreements: list[Agreement] = field(default_factory=list)
    trust: dict[str, float] = field(default_factory=dict)        # countryID -> 0..1
    enemies: list[int] = field(default_factory=list)
    # our own goals (bot.py reviews them): the power we expand against, the centres we go for, when they were last
    # reviewed, and centres a player told us to forget
    target: int | None = None
    aims: list[int] = field(default_factory=list)
    goals_turn: int = -1
    skip_aims: list[int] = field(default_factory=list)
    conversations: dict[str, list[dict]] = field(default_factory=dict)   # countryID -> [{from, text, turn}]
    seen_message_ids: list[int] = field(default_factory=list)
    message_cursor: int | None = None
    phase_key: str = ""
    phase_started_at: float = 0.0
    sent_this_phase: dict[str, int] = field(default_factory=dict)
    openers_sent_phase: str = ""
    history_checked_turn: int = -1
    last_submission: str = ""
    journal: list[str] = field(default_factory=list)
    pending: dict[str, dict] = field(default_factory=dict)   # countryID -> {"turn", "proposals", "text"} we sent
    finished_message_sent: bool = False
    # what we have proposed to each country unprompted ('peace', 'alliance:5', 'dmz:12'), so we never pester a
    # player with the same offer: countryID -> keys. Peace may be offered again once an agreed peace has lapsed.
    offers: dict[str, list[str]] = field(default_factory=dict)
    draw_voted: bool = False

    # ------------------------------------------------------------------ persistence
    @classmethod
    def load(cls, path: Path, game_id: int, country: int) -> "GameMemory":
        if path.exists():
            try:
                data = json.loads(path.read_text())
                data["agreements"] = [Agreement(**a) for a in data.get("agreements", [])]
                if "offers" not in data:
                    # written before offers were remembered: anyone we've talked to has had our peace offer
                    data["offers"] = {c: ["peace"] for c, conv in data.get("conversations", {}).items() if conv}
                    for c, pend in data.get("pending", {}).items():
                        data["offers"].setdefault(c, ["peace"]).extend(
                            k for p in pend.get("proposals", [])
                            for k in offer_keys(p["type"], p.get("territories"), p.get("against")))
                data["offers"] = {c: list(dict.fromkeys(keys)) for c, keys in data["offers"].items()}
                mem = cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
                if mem.game_id == game_id and mem.country == country:
                    return mem
            except (ValueError, TypeError):
                pass
        return cls(game_id=game_id, country=country)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=1))
        os.replace(tmp, path)

    # ------------------------------------------------------------------ helpers
    def get_trust(self, country: int) -> float:
        return self.trust.get(str(country), 0.5)

    def adjust_trust(self, country: int, delta: float) -> None:
        self.trust[str(country)] = max(0.0, min(1.0, self.get_trust(country) + delta))

    def log(self, turn_text: str, text: str) -> None:
        self.journal.append(f"[{turn_text}] {text}")
        self.journal = self.journal[-200:]

    def add_message(self, country: int, sender: str, text: str, turn: int) -> None:
        conv = self.conversations.setdefault(str(country), [])
        conv.append({"from": sender, "text": text, "turn": turn})
        self.conversations[str(country)] = conv[-30:]

    def conversation(self, country: int, last: int = 10) -> list[dict]:
        return self.conversations.get(str(country), [])[-last:]

    def mark_seen(self, message_id: int) -> None:
        self.seen_message_ids.append(message_id)
        self.seen_message_ids = self.seen_message_ids[-500:]

    def offered(self, country: int, key: str) -> bool:
        return key in self.offers.get(str(country), [])

    def note_offers(self, country: int, keys: list[str]) -> None:
        made = self.offers.setdefault(str(country), [])
        made.extend(k for k in keys if k not in made)

    def add_agreement(self, ag: Agreement) -> None:
        if ag.kind in ("peace", "alliance") and self.offered(ag.country, "peace"):
            self.offers[str(ag.country)].remove("peace")     # so we may offer to renew it once it lapses
        # replace an equivalent older agreement rather than piling up duplicates
        self.agreements = [a for a in self.agreements if not (
            a.kind == ag.kind and a.country == ag.country and a.territories == ag.territories
            and a.frm == ag.frm and a.to == ag.to and a.phase == ag.phase
            and (ag.kind != "directive" or (a.action == ag.action and a.against == ag.against)))]
        self.agreements.append(ag)

    def active(self, turn: int, phase_key: str | None = None, kind: str | None = None,
               country: int | None = None) -> list[Agreement]:
        return [a for a in self.agreements if a.active(turn, phase_key)
                and (kind is None or a.kind == kind) and (country is None or a.country == country)]

    def break_with(self, country: int) -> None:
        """They attacked us: drop everything we agreed with them and treat them as an enemy."""
        self.agreements = [a for a in self.agreements if a.country != country]
        if country not in self.enemies:
            self.enemies.append(country)

    def forgive(self, country: int) -> None:
        """Stop treating them as an enemy (agreements broken earlier stay broken)."""
        if country in self.enemies:
            self.enemies.remove(country)

    def relations(self, turn: int, phase_key: str) -> Relations:
        rel = Relations(enemies=set(self.enemies), target=self.target, aims=set(self.aims))
        for a in self.active(turn, phase_key):
            if a.kind in ("peace", "alliance") and a.country not in self.enemies:
                rel.peace.add(a.country)
                if a.kind == "alliance":
                    rel.allies.add(a.country)
            elif a.kind == "dmz":
                rel.dmz.update(a.territories)
            elif a.kind == "support":
                rel.promised_supports.append((a.country, a.frm, a.to))
            elif a.kind == "order" and a.frm is not None:
                rel.promised_orders.append(PromisedOrder(a.country, a.frm, a.action or ("move" if a.to else "hold"),
                                                         a.to, a.helped, tuple(a.territories), a.source))
            elif a.kind == "their_support" and a.frm is not None and a.to is not None:
                rel.offered_supports.append((a.country, a.frm, a.to))
            elif a.kind == "directive":
                if a.action == "attack" and a.against is not None:
                    rel.attack.add(a.against)
                    rel.exclusive |= a.exclusive
                elif a.action == "avoid" and a.against is not None:
                    rel.spared.add(a.against)
                elif a.action == "take":
                    rel.take.update(a.territories)
                elif a.action == "defend":
                    rel.defend.update(a.territories)
        if rel.attack:
            # being asked to attack someone outweighs a pact with them
            rel.peace -= rel.attack
            rel.allies -= rel.attack
            rel.spared -= rel.attack
        return rel
