"""Orders and the legal options for each unit, mirroring webDiplomacy's own order validation.

Everything the bot submits comes from these generators, so every order it sends is one the server accepts:

* Diplomacy: Hold; Move along a coastal border (or via a convoy chain of our own fleets); Support hold of any
  occupied territory we could move to; Support move of a unit that can reach the target, by land or by a convoy chain
  of anyone's fleets (not including ours), into a territory we could reach; Convoy (a fleet at sea carrying one of our armies along a chain of our fleets).
* Retreats: Retreat to an adjacent, empty territory that was not the attacker's origin and saw no standoff; Disband.
* Builds: Build Army / Build Fleet on our own unoccupied home centres (any owned centre in build-anywhere variants);
  Destroy one of our units; Wait to leave a build unused.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .state import GameState, Unit

MOVEMENT_TYPES = ("Hold", "Move", "Support hold", "Support move", "Convoy")


@dataclass(frozen=True)
class Order:
    type: str
    terr: int | None             # the ordered unit's territory (build site for builds)
    to: int | None = None
    frm: int | None = None
    via_convoy: bool = False
    convoy_path: tuple[int, ...] = ()
    unit_type: str | None = None
    country: int | None = None

    def to_api(self) -> dict:
        """The order object game/orders expects. Every key must be present, even when unused."""
        body = {
            "type": self.type,
            "terrID": self.terr,
            "toTerrID": self.to,
            "fromTerrID": self.frm,
            "viaConvoy": "Yes" if self.via_convoy else "No",
        }
        if self.convoy_path:
            body["convoyPath"] = list(self.convoy_path)
        return body

    def describe(self, state: GameState, short: bool = False) -> str:
        """The order in words: "A Paris -> Burgundy", or with `short` as players write it, "A Par -> Bur"."""
        n = state.map.abbreviation if short else state.map.name
        u = "A" if self.unit_type == "Army" else "F"
        if self.type == "Hold":
            return f"{u} {n(self.terr)} holds"
        if self.type == "Move":
            return f"{u} {n(self.terr)} -> {n(self.to)}" + (" (via convoy)" if self.via_convoy else "")
        if self.type == "Support hold":
            return f"{u} {n(self.terr)} supports {n(self.to)} to hold"
        if self.type == "Support move":
            via = " (via convoy)" if self.convoy_path else ""
            return f"{u} {n(self.terr)} supports {n(self.frm)} -> {n(self.to)}{via}"
        if self.type == "Convoy":
            return f"F {n(self.terr)} convoys {n(self.frm)} -> {n(self.to)}"
        if self.type == "Retreat":
            return f"{u} {n(self.terr)} retreats to {n(self.to)}"
        if self.type == "Disband":
            return f"{u} {n(self.terr)} disbands"
        if self.type in ("Build Army", "Build Fleet"):
            return f"{self.type} in {n(self.to)}"
        if self.type == "Destroy":
            return f"Destroy unit in {n(self.to)}"
        return self.type


# ---------------------------------------------------------------------- diplomacy phase
def convoy_routes(state: GameState, army: Unit, fleets: set[int] | None = None) -> dict[int, tuple[int, ...]]:
    """Destinations an army on a coast can reach by a chain of fleets at sea, with the shortest chain. The fleets are
    our own unless `fleets` names the sea territories to use.

    Returns {destination coast id: (army terr, fleet terr, ..., last fleet terr)}, the convoyPath format the server
    checks. Destinations reachable by a plain move are left out.
    """
    gmap = state.map
    if army.type != "Army" or gmap.terr[army.terr].type != "Coast":
        return {}
    if fleets is None:
        fleets = {u.terr for u in state.my_units if u.type == "Fleet" and gmap.terr[u.terr].type == "Sea"}
    if not fleets:
        return {}
    direct = {gmap.parent(t) for t in gmap.move_targets("Army", army.terr)}
    routes: dict[int, tuple[int, ...]] = {}
    queue = deque()
    for t, (_, fleet_ok) in gmap.terr[army.terr].borders.items():
        if fleet_ok and t in fleets:
            queue.append((t, (army.terr, t)))
    seen = {p[-1] for _, p in queue}
    while queue:
        sea, path = queue.popleft()
        for t, (_, fleet_ok) in gmap.terr[sea].borders.items():
            if not fleet_ok:
                continue
            tt = gmap.terr[t]
            if tt.type == "Sea" and t in fleets and t not in seen:
                seen.add(t)
                queue.append((t, path + (t,)))
            elif tt.type == "Coast" and not tt.is_child and t != gmap.parent(army.terr) and t not in direct:
                routes.setdefault(t, path)
    return routes


def unit_options(state: GameState, unit: Unit) -> list[Order]:
    """Every legal Diplomacy-phase order for one of our units."""
    gmap = state.map
    base = dict(terr=unit.terr, unit_type=unit.type, country=unit.country)
    opts = [Order("Hold", **base)]
    my_parent = gmap.parent(unit.terr)

    for to in gmap.move_targets(unit.type, unit.terr):
        opts.append(Order("Move", to=to, **base))
    for to, path in convoy_routes(state, unit).items():
        opts.append(Order("Move", to=to, via_convoy=True, convoy_path=path, **base))

    reach = gmap.support_reach(unit.type, unit.terr)
    # a supported army may be convoyed by anyone's fleets, but not by the supporting unit itself
    any_fleets = {u.terr for u in state.units if u.type == "Fleet" and not u.retreating
                  and gmap.terr[u.terr].type == "Sea" and u.terr != unit.terr}
    for other in state.units:
        if other.retreating:
            continue
        op = gmap.parent(other.terr)
        if op == my_parent:
            continue
        # Support hold: the target must be occupied and somewhere we could move to
        if any(gmap.parent(t) == op for t in gmap.move_targets(unit.type, unit.terr)):
            opts.append(Order("Support hold", to=op, **base))
        # Support move: the other unit must be able to reach the target, which we must be able to reach too
        for target in gmap.support_reach(other.type, other.terr):
            if target != my_parent and target != op and target in reach:
                opts.append(Order("Support move", to=target, frm=op, **base))
        # Support move of a convoyed army: the server wants the convoy chain with it
        for target, path in convoy_routes(state, other, any_fleets).items():
            if target != my_parent and target in reach:
                opts.append(Order("Support move", to=target, frm=op, convoy_path=path, **base))

    if unit.type == "Fleet" and gmap.terr[unit.terr].type == "Sea":
        for army in state.my_units:
            if army.type != "Army":
                continue
            for dest, path in convoy_routes(state, army).items():
                if unit.terr in path:
                    opts.append(Order("Convoy", to=dest, frm=gmap.parent(army.terr), convoy_path=path, **base))
    return opts


# ---------------------------------------------------------------------- retreats
def retreat_options(state: GameState, unit: Unit) -> list[Order]:
    gmap = state.map
    base = dict(terr=unit.terr, unit_type=unit.type, country=unit.country)
    opts = []
    attacker_from = state.occupied_from.get(gmap.parent(unit.terr))
    for to in gmap.move_targets(unit.type, unit.terr):
        p = gmap.parent(to)
        if p == attacker_from or p in state.standoffs or state.unit_at(p) is not None:
            continue
        opts.append(Order("Retreat", to=to, **base))
    opts.append(Order("Disband", **base))
    return opts


# ---------------------------------------------------------------------- builds
def build_count(state: GameState) -> int:
    """Positive: builds available. Negative: units to destroy. Read from our placeholder orders."""
    slots = state.order_slots
    if not slots:
        return 0
    if any(s.get("type") == "Destroy" for s in slots):
        return -len(slots)
    return len(slots)


def build_sites(state: GameState) -> list[int]:
    gmap = state.map
    if gmap.build_anywhere:
        centres = [t for t, c in state.sc_owner.items() if c == state.me]
    else:
        centres = [t for t in gmap.home_centers(state.me) if state.sc_owner.get(t) == state.me]
    return [t for t in centres if state.unit_at(t, include_retreating=True) is None]


def build_options(state: GameState, site: int) -> list[Order]:
    gmap = state.map
    t = gmap.terr[site]
    opts = []
    if t.type != "Sea":
        opts.append(Order("Build Army", terr=site, to=site, unit_type="Army", country=state.me))
    if t.type == "Coast":
        coasts = gmap.children(site)
        for c in coasts or [site]:
            opts.append(Order("Build Fleet", terr=c, to=c, unit_type="Fleet", country=state.me))
    return opts


def destroy_options(state: GameState) -> list[Order]:
    """Units we may destroy. The server only accepts a Destroy where the territory is ours (wD_TerrStatus.countryID),
    which after an autumn turn is wherever our units stand on land; units at sea are offered only as a last resort."""
    gmap = state.map
    opts = [Order("Destroy", terr=gmap.parent(u.terr), to=gmap.parent(u.terr), unit_type=u.type, country=state.me)
            for u in state.my_units]
    owned = [o for o in opts if state.owner.get(o.to) == state.me]
    return owned or opts


def wait_order() -> Order:
    return Order("Wait", terr=None)
