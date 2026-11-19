"""A snapshot of one game from one country's point of view, built from the public files and game/playercontext."""
from __future__ import annotations

from dataclasses import dataclass, field

from .mapdata import GameMap


@dataclass(frozen=True)
class Unit:
    country: int
    type: str          # 'Army' or 'Fleet'
    terr: int          # the unit's territory, coast-specific for fleets on split coasts
    retreating: bool = False
    id: int | None = None


@dataclass
class Member:
    country: int
    name: str
    status: str
    supply_centers: int
    units: int
    username: str | None = None
    is_bot: bool = False


@dataclass
class GameState:
    map: GameMap
    game_id: int
    turn: int
    phase: str                      # 'Diplomacy', 'Retreats', 'Builds', 'Pre-game', 'Finished'
    turn_text: str                  # e.g. 'Autumn, 1901'
    me: int                         # our countryID
    press_type: str = "Regular"
    process_time: int | None = None
    game_over: str = "No"
    units: list[Unit] = field(default_factory=list)
    sc_owner: dict[int, int] = field(default_factory=dict)      # supply centre (parent id) -> countryID
    owner: dict[int, int] = field(default_factory=dict)         # any territory (parent id) -> countryID
    standoffs: set[int] = field(default_factory=set)            # parent ids that can't be retreated into
    occupied_from: dict[int, int] = field(default_factory=dict) # parent id -> parent id the attacker came from
    members: dict[int, Member] = field(default_factory=dict)
    order_slots: list[dict] = field(default_factory=list)       # our placeholder orders from playercontext
    history: list[dict] = field(default_factory=list)           # history.json phases, oldest first
    order_status: dict[int, list[str] | None] = field(default_factory=dict)  # status.json; None when hidden

    # ------------------------------------------------------------------ construction
    @classmethod
    def build(cls, gmap: GameMap, game_json: dict, context: dict, history_json: dict | None = None,
              status_json: dict | None = None) -> "GameState":
        ctx_game = context.get("game", {})
        me = context["member"]["countryID"] if context.get("member") else 0
        state = cls(
            map=gmap,
            game_id=int(ctx_game.get("gameID", game_json["gameID"])),
            turn=int(ctx_game.get("turn", game_json["turn"])),
            phase=ctx_game.get("phase", game_json["phase"]),
            turn_text=game_json.get("turnText", ""),
            me=me,
            press_type=ctx_game.get("pressType", game_json.get("pressType", "Regular")),
            process_time=ctx_game.get("processTime", game_json.get("processTime")),
            game_over=ctx_game.get("gameOver", game_json.get("gameOver", "No")),
        )
        for u in game_json.get("units", []):
            state.units.append(Unit(country=u["countryID"], type=u["type"], terr=u["terrID"],
                                    retreating=bool(u.get("retreating")), id=u.get("id")))
        for t in game_json.get("territories", []):
            tid = t["terrID"]
            if t.get("ownerCountryID"):
                state.owner[gmap.parent(tid)] = t["ownerCountryID"]
                if gmap.terr[tid].supply:
                    state.sc_owner[gmap.parent(tid)] = t["ownerCountryID"]
            if t.get("standoff"):
                state.standoffs.add(gmap.parent(tid))
            if t.get("occupiedFromTerrID"):
                state.occupied_from[gmap.parent(tid)] = gmap.parent(t["occupiedFromTerrID"])
        for m in game_json.get("members", []):
            user = m.get("user") or {}
            state.members[m["countryID"]] = Member(
                country=m["countryID"], name=m.get("country") or gmap.country_name(m["countryID"]),
                status=m.get("status", "Playing"), supply_centers=m.get("supplyCenterNo") or 0,
                units=m.get("unitNo") or 0, username=user.get("username"),
                is_bot="Bot" in (user.get("type") or []),
            )
        if context.get("orders"):
            state.order_slots = list(context["orders"].get("orders") or [])
        if status_json and (status_json.get("turn"), status_json.get("phase")) == (state.turn, state.phase):
            state.order_status = {m["countryID"]: m.get("orderStatus") for m in status_json.get("members", [])}
        if history_json:
            state.history = list(history_json.get("phases") or [])
            state.standoffs |= state._standoffs_from_history()
        return state

    def humans(self) -> set[int]:
        """Countries a person is playing (in an anonymous game every player looks human)."""
        return {c for c, m in self.members.items() if not m.is_bot and m.status == "Playing" and c != self.me}

    def humans_ready(self) -> bool:
        """Whether every human still playing has marked their orders ready (or has nothing to order)."""
        return all_ready(self.humans(), self.order_status)

    def _standoffs_from_history(self) -> set[int]:
        """Sea zones aren't listed in game.json, so find bounces there from the last adjudicated movement phase."""
        if self.phase != "Retreats":
            return set()
        last = self.last_movement_phase()
        if not last:
            return set()
        attempts: dict[int, int] = {}
        succeeded: set[int] = set()
        for o in last.get("orders") or []:
            if o.get("type") == "Move" and o.get("toTerrID"):
                p = self.map.parent(o["toTerrID"])
                attempts[p] = attempts.get(p, 0) + 1
                if o.get("success"):
                    succeeded.add(p)
        return {p for p, n in attempts.items() if n >= 2 and p not in succeeded and self.unit_at(p) is None}

    # ------------------------------------------------------------------ queries
    @property
    def season(self) -> str:
        return self.turn_text.split(",")[0].strip() if self.turn_text else ("Spring" if self.turn % 2 == 0 else "Autumn")

    @property
    def year(self) -> int:
        try:
            return int(self.turn_text.split(",")[1])
        except (IndexError, ValueError):
            return 1901 + self.turn // 2

    @property
    def is_fall(self) -> bool:
        return self.season in ("Autumn", "Fall")

    def unit_at(self, terr: int, include_retreating: bool = False) -> Unit | None:
        p = self.map.parent(terr)
        for u in self.units:
            if self.map.parent(u.terr) == p and (include_retreating or not u.retreating):
                return u
        return None

    def units_of(self, country: int) -> list[Unit]:
        return [u for u in self.units if u.country == country and not u.retreating]

    @property
    def my_units(self) -> list[Unit]:
        return self.units_of(self.me)

    @property
    def my_retreating_units(self) -> list[Unit]:
        return [u for u in self.units if u.country == self.me and u.retreating]

    def sc_count(self, country: int) -> int:
        return sum(1 for c in self.sc_owner.values() if c == country)

    def active_countries(self) -> list[int]:
        return [c for c, m in self.members.items() if m.status in ("Playing", "Left") and self.sc_count(c) > 0]

    def neighbours_of(self, country: int, radius: int = 1) -> set[int]:
        """Countries whose units or centres are within `radius` moves of this country's units or centres."""
        mine = {self.map.parent(u.terr) for u in self.units_of(country)}
        mine |= {t for t, c in self.sc_owner.items() if c == country}
        near = set(mine)
        for _ in range(radius):
            for t in list(near):
                near |= self.map.neighbours(t)
        out = set()
        for u in self.units:
            if u.country != country and self.map.parent(u.terr) in near:
                out.add(u.country)
        for t, c in self.sc_owner.items():
            if c != country and t in near:
                out.add(c)
        return out

    def last_movement_phase(self) -> dict | None:
        """The most recent adjudicated Diplomacy phase in history.json (the last entry is the phase in progress)."""
        done = self.history[:-1] if self.history else []
        for ph in reversed(done):
            if ph.get("phase") == "Diplomacy" and ph.get("orders"):
                return ph
        return None

    def unit_label(self, u: Unit) -> str:
        return f"{'A' if u.type == 'Army' else 'F'} {self.map.name(u.terr)}"


def all_ready(countries: set[int], order_status: dict[int, list[str] | None]) -> bool:
    """Whether each of these countries is Ready (or has no orders) by status.json; False if any status is hidden."""
    return bool(countries) and all(bool({"Ready", "None"} & set(order_status.get(c) or [])) for c in countries)
