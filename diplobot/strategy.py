"""A simple heuristic planner. Not strong, but sensible, and it never produces an illegal order.

Each unit's options come from orders.py. Moves are scored by how close they bring us to supply centres we don't own
(weighted up in autumn, when centres change hands), holds by whether they protect a centre, and the best
non-conflicting set is picked greedily. Spare units then support contested moves or threatened holds. Agreements made
in press shape the scores: we don't walk into a partner's units, centres or demilitarised zones, and moves, holds
and supports we promised are given first.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .orders import (Order, build_count, build_options, build_sites, destroy_options, retreat_options,
                     unit_options, wait_order)
from .state import GameState, Unit


ORDER_ACTIONS = ("move", "hold", "leave", "support", "convoy")


@dataclass(frozen=True)
class PromisedOrder:
    """An order for one of our units that someone asked for and we agreed to."""
    country: int                 # who asked
    unit: int                    # parent id of our unit
    action: str                  # one of ORDER_ACTIONS; 'leave' is any move out of where the unit is
    to: int | None = None        # move: destination; support/convoy: the target of the helped move (None: hold)
    helped: int | None = None    # support/convoy: parent id of the unit supported or convoyed
    avoid: tuple[int, ...] = ()  # leave: parent ids it mustn't move into ("out of the Balkans")
    source: str = ""             # the message they asked in, word for word


def order_for(state: GameState, options: list[Order], action: str, to: int | None = None,
              helped: int | None = None, prefer_convoy: bool = False) -> Order | None:
    """The legal order among a unit's options that does what was asked, or None. 'leave' isn't resolved here: any
    move out will do, so the planner picks one."""
    m = state.map
    if action == "hold":
        return next((o for o in options if o.type == "Hold"), None)
    if action == "move":
        moves = [o for o in options if o.type == "Move" and to is not None and m.parent(o.to) == to]
        return min(moves, key=lambda o: o.via_convoy != prefer_convoy, default=None)
    if action == "support":
        if to is None:
            return next((o for o in options if o.type == "Support hold" and o.to == helped), None)
        return next((o for o in options if o.type == "Support move" and o.frm == helped and o.to == to), None)
    if action == "convoy":
        return next((o for o in options if o.type == "Convoy" and o.frm == helped and to is not None
                     and m.parent(o.to) == to), None)
    return None


def keeps(state: GameState, order: Order, promise: PromisedOrder) -> bool:
    """Whether an order does what we promised."""
    m = state.map
    if promise.action == "leave":
        return order.type == "Move" and m.parent(order.to) not in promise.avoid
    if promise.action == "move":
        return order.type == "Move" and m.parent(order.to) == promise.to
    if promise.action == "hold":
        return order.type == "Hold"
    if promise.action == "support":
        if promise.to is None:
            return order.type == "Support hold" and order.to == promise.helped
        return order.type == "Support move" and order.frm == promise.helped and order.to == promise.to
    if promise.action == "convoy":
        return order.type == "Convoy" and order.frm == promise.helped and m.parent(order.to) == promise.to
    return False


@dataclass
class Relations:
    """What diplomacy has established, from our side, for the phase being planned."""
    peace: set[int] = field(default_factory=set)          # countries we've agreed not to attack
    allies: set[int] = field(default_factory=set)         # countries we're actively working with
    enemies: set[int] = field(default_factory=set)        # countries that attacked or betrayed us
    dmz: set[int] = field(default_factory=set)            # parent territory ids we agreed to keep out of
    promised_supports: list[tuple[int, int, int | None]] = field(default_factory=list)
    # (country we promised, from parent id, to parent id or None for a support hold)
    offered_supports: list[tuple[int, int, int]] = field(default_factory=list)
    # (country that offered, from parent id of our unit, to parent id): they said they'd support this move of ours
    promised_orders: list["PromisedOrder"] = field(default_factory=list)   # orders for our units they asked for
    # our own goals, which the bot chooses and revises itself (bot.py): a power to expand against and centres to take
    target: int | None = None
    aims: set[int] = field(default_factory=set)
    held_target: int | None = None      # our own target, waiting while a player's goals come first
    # goals a player set us ("directives"): powers to attack, powers to leave alone, places to take or defend
    attack: set[int] = field(default_factory=set)
    spared: set[int] = field(default_factory=set)
    exclusive: bool = False                               # attack only the powers in `attack`, nobody else
    take: set[int] = field(default_factory=set)
    defend: set[int] = field(default_factory=set)

    def friendly(self, country: int) -> bool:
        """Partners: we neither attack them nor fear them."""
        return country in self.peace or country in self.allies

    def spare(self, country: int) -> bool:
        """Powers we won't attack. Sparing someone ("attack only Italy") isn't trusting them: their units still
        count as threats."""
        if country in self.attack:
            return False
        return self.friendly(country) or country in self.spared or self.exclusive


@dataclass
class Plan:
    orders: list[Order]
    notes: list[str] = field(default_factory=list)       # human-readable reasons, for logs and the LLM
    wanted: set[int] = field(default_factory=set)        # parent ids we're moving into or would like to
    broken: list[str] = field(default_factory=list)      # promised orders the plan doesn't keep (should be none)


class Planner:
    def __init__(self, state: GameState, relations: Relations | None = None, seed: int | None = None,
                 noise: float = 0.6):
        self.s = state
        self.m = state.map
        self.rel = relations or Relations()
        self.rng = random.Random(seed)
        self.noise = noise

    # ------------------------------------------------------------------ valuations
    def sc_value(self, p: int) -> float:
        if not self.m.terr[p].supply:
            return 0.0
        owner = self.s.sc_owner.get(p)
        if owner == self.s.me:
            return 0.0
        aim = 2.0 if p in self.rel.aims else 0.0
        if owner is None:
            return 10.0 + aim
        if self.rel.spare(owner):
            return 0.5
        v = 7.0 + aim
        if owner in self.rel.enemies or owner == self.rel.target:
            v += 3.0
        if owner in self.rel.attack:
            v += 7.0        # a player's goal outweighs our own target (+3)
        return v

    def proximity(self, unit_type: str, terr: int) -> float:
        """How promising a position is: nearby centres we want, discounted by distance."""
        total = 0.0
        for p, d in self.m.distances(unit_type, terr).items():
            if d > 4:
                continue
            v = self.sc_value(p) + (8.0 if p in self.rel.take and not self._ours_already(p) else 0.0)
            if v and p not in self.rel.dmz:
                total += v * (0.45 ** d)
        return total

    def _ours_already(self, p: int) -> bool:
        """A place we were asked to take that we hold: a centre we own, or anywhere else our unit stands."""
        if self.m.terr[p].supply:
            return self.s.sc_owner.get(p) == self.s.me
        u = self.s.unit_at(p)
        return bool(u and u.country == self.s.me)

    def threats(self, p: int) -> list[Unit]:
        """Foreign, non-friendly units that could move into p next turn."""
        out = []
        for u in self.s.units:
            if u.retreating or u.country == self.s.me or self.rel.friendly(u.country):
                continue
            if any(self.m.parent(t) == p for t in self.m.move_targets(u.type, u.terr)):
                out.append(u)
        return out

    def _jitter(self) -> float:
        return self.rng.uniform(0, self.noise)

    # ------------------------------------------------------------------ movement
    def _score(self, unit: Unit, order: Order, jitter: bool = True) -> float:
        s, m = self.s, self.m
        here = m.parent(unit.terr)
        here_is_sc = m.terr[here].supply
        here_owner = s.sc_owner.get(here)

        if order.type == "Hold":
            score = 0.3 * self.proximity(unit.type, unit.terr)
            if here_is_sc and here_owner == s.me and self.threats(here):
                score += 6.0 + 2.0 * s.is_fall
            if here_is_sc and here_owner != s.me and s.is_fall:
                score += 2.5 * self.sc_value(here) + 4.0   # sit on it so it becomes ours
            if here in self.rel.dmz:
                score -= 30.0         # we agreed to keep this space empty: move out
            if here in self.rel.defend:
                score += 10.0         # asked to hold on to it
            if here in self.rel.take and not self._ours_already(here):
                score += 6.0          # we got in; sit on it until it's ours
            return score + (self._jitter() if jitter else 0.0)

        if order.type != "Move":
            return -1.0

        p = m.parent(order.to)
        score = self.proximity(unit.type, order.to)
        score += self.sc_value(p) * (1.6 if s.is_fall else 0.9)
        if order.via_convoy:
            score -= 1.5
        occupant = s.unit_at(p)
        offered = any(frm == here and to == p for _, frm, to in self.rel.offered_supports)
        if occupant and occupant.country != s.me:
            if self.rel.spare(occupant.country):
                score -= 60.0
            elif not offered and occupant.country not in self.rel.attack:
                score *= 0.6          # an attack needs support to work; the support pass adds it
        if offered:
            score += 5.0              # someone promised to support exactly this move
        if occupant and occupant.country in self.rel.attack:
            score += 3.0              # asked to attack them
        if p in self.rel.take and not self._ours_already(p):
            score += 12.0
        if p in self.rel.defend and occupant is None:
            score += 6.0
        if here in self.rel.defend:
            score -= 10.0
        if p in self.rel.dmz:
            score -= 45.0
        owner = s.sc_owner.get(p)
        if owner and owner != s.me and self.rel.spare(owner):
            score -= 40.0
        home_of = m.terr[p].home_country
        if home_of and home_of != s.me and self.rel.spare(home_of):
            score -= 15.0
        # Leaving a centre that someone could walk into
        if here_is_sc and here_owner == s.me and self.threats(here):
            score -= 5.0 + 4.0 * s.is_fall
        if here_is_sc and here_owner != s.me and s.is_fall:
            score -= 2.5 * self.sc_value(here)
        return score + (self._jitter() if jitter else 0.0)

    def _hostile_strength(self, p: int, exclude: Unit | None = None) -> float:
        """A rough guess at the strongest non-friendly force that could contest p next turn: per country, its units
        that could move in (one counts) plus those that could support (half each). A unit already in p counts
        as its holder."""
        s, m = self.s, self.m
        best = 0.0
        by_country: dict[int, list[Unit]] = {}
        for u in s.units:
            if u.retreating or u.country == s.me or self.rel.friendly(u.country) or u is exclude:
                continue
            by_country.setdefault(u.country, []).append(u)
        for country, us in by_country.items():
            holder = next((u for u in us if m.parent(u.terr) == p), None)
            movers = [u for u in us if u is not holder and
                      any(m.parent(t) == p for t in m.move_targets(u.type, u.terr))]
            supporters = [u for u in us if u is not holder and p in m.support_reach(u.type, u.terr)]
            if holder is None and not movers:
                continue
            strength = 1.0 + 0.5 * max(0, len(supporters) - (0 if holder else 1))
            best = max(best, strength)
        return best

    def _add_supports(self, units, options, assigned, claimed, notes, fixed=frozenset()) -> None:
        s, m = self.s, self.m

        def vacating(u: Unit) -> bool:
            here = m.parent(u.terr)
            return any(v is not u and x.type == "Move" and m.parent(x.to) == here for v, x in assigned.items())

        committed: set[Unit] = set(fixed)  # promised orders, movers in a backed attack, and their supporters

        def cost(u: Unit) -> float | None:
            """What u gives up by supporting instead of doing its current order (None: it can't)."""
            if u in committed:
                return None
            o = assigned[u]
            if o.type == "Hold":
                return 0.0             # a supporting unit still holds its ground
            if o.type != "Move" or vacating(u):
                return None
            hold = Order("Hold", terr=u.terr, unit_type=u.type, country=u.country)
            return max(0.0, self._score(u, o, jitter=False) - self._score(u, hold, jitter=False))

        attacks = []
        for u, o in assigned.items():
            if o.type != "Move":
                continue
            p = m.parent(o.to)
            defence = self._hostile_strength(p)
            if defence <= 0:
                continue
            occupant = s.unit_at(p)
            gain = self._score(u, o, jitter=False) + (3.0 if occupant and occupant.country != s.me else 0.0)
            if (occupant and occupant.country in self.rel.attack) or p in self.rel.take:
                gain += 4.0             # what we were asked to do: worth more supports
            attacks.append((gain, defence, u, o))
        attacks.sort(key=lambda x: -x[0])
        for gain, defence, mover, mv in attacks:
            p, frm = m.parent(mv.to), m.parent(mover.terr)
            strength = 1.0 + sum(1 for _, f, t in self.rel.offered_supports if f == frm and t == p)
            candidates = []
            for v in units:
                if v is mover:
                    continue
                c = cost(v)
                sup = next((x for x in options[v] if x.type == "Support move" and x.to == p and x.frm == frm), None)
                if c is not None and sup is not None:
                    candidates.append((c, v, sup))
            candidates.sort(key=lambda x: x[0])
            chosen, spent = [], 0.0
            for c, v, sup in candidates:
                if strength > defence:
                    break
                if spent + c > gain:
                    break
                chosen.append((v, sup))
                spent += c
                strength += 1
            if strength <= defence:
                continue                # not enough to make it work: don't waste the units
            for v, sup in chosen:
                if assigned[v].type == "Move":
                    claimed.discard(m.parent(assigned[v].to))
                assigned[v] = sup
                committed.add(v)
            if chosen:
                committed.add(mover)
                notes.append(f"{s.unit_label(mover)} -> {m.name(p)} with {len(chosen)} support(s)")

        # threatened centres we hold: support the holder if someone could take it
        for u, o in list(assigned.items()):
            here = m.parent(u.terr)
            if o.type == "Move" or not ((m.terr[here].supply and s.sc_owner.get(here) == s.me)
                                        or here in self.rel.defend):
                continue
            threat = self._hostile_strength(here, exclude=None)
            if threat < 1.0:
                continue
            need = int(threat)          # strength 1 + need supports beats a threat of `need`... roughly
            for c, v, sup in sorted(((cost(v), v, x) for v in units if v is not u for x in options[v]
                                     if x.type == "Support hold" and x.to == here), key=lambda t: (t[0] is None, t[0] or 0)):
                if need <= 0:
                    break
                if c is None or c > self.sc_value(here) + 6.0:
                    continue
                if assigned[v].type not in ("Hold", "Move"):
                    continue
                if assigned[v].type == "Move":
                    claimed.discard(m.parent(assigned[v].to))
                assigned[v] = sup
                committed.add(v)
                need -= 1

    def promises(self, units: list[Unit], options: dict[Unit, list[Order]], resolve_leave: bool = True
                 ) -> tuple[dict[Unit, Order], set[int], list[str], set[Unit], list[tuple["PromisedOrder", Unit]]]:
        """The orders we promised, then the supports we promised. Returns (orders by unit, parent ids those orders
        claim, notes, the units they fix, and the 'leave' promises left for the caller to resolve). With
        resolve_leave, this picks each leaving unit's move itself (the heuristic way) and the last list is empty;
        without, those units are kept out of the promised supports and left to the caller."""
        s, m = self.s, self.m
        assigned: dict[Unit, Order] = {}
        notes: list[str] = []
        claimed: set[int] = set()
        convoyed = {(p.helped, p.to) for p in self.rel.promised_orders if p.action == "convoy"}
        leaving = []
        for po in self.rel.promised_orders:
            u = next((u for u in units if m.parent(u.terr) == po.unit and u not in assigned
                      and all(u is not lu for _, lu in leaving)), None)
            if u is None:
                continue
            if po.action == "leave":
                leaving.append((po, u))     # after the others, so it can keep out of the spaces they take
                continue
            match = order_for(s, options[u], po.action, po.to, po.helped,
                              prefer_convoy=(po.unit, po.to) in convoyed)
            if match:
                assigned[u] = match
                claimed.add(m.parent(match.to) if match.type == "Move" else po.unit)
                notes.append(f"doing as {m.country_name(po.country)} asked: {match.describe(s)}")
        for po, u in (leaving if resolve_leave else []):
            moves = [o for o in options[u] if o.type == "Move" and m.parent(o.to) not in claimed
                     and m.parent(o.to) not in po.avoid]
            # not into a space one of our own units stays in, and by land or sea before by convoy
            free = [o for o in moves if not (s.unit_at(o.to) and s.unit_at(o.to).country == s.me
                                             and (s.unit_at(o.to) not in assigned
                                                  or assigned[s.unit_at(o.to)].type != "Move"))]
            pool = [o for o in (free or moves) if not o.via_convoy] or free or moves
            if pool:
                best = max(pool, key=lambda o: self._score(u, o))
                assigned[u] = best
                claimed.add(m.parent(best.to))
                notes.append(f"doing as {m.country_name(po.country)} asked: {best.describe(s)}")
        unresolved = [] if resolve_leave else leaving
        for country, frm, to in self.rel.promised_supports:
            for u in units:
                if u in assigned or any(u is lu for _, lu in unresolved):
                    continue
                want_type = "Support hold" if to is None else "Support move"
                match = next((o for o in options[u] if o.type == want_type and
                              (o.to == frm if to is None else (o.frm == frm and o.to == to))), None)
                if match:
                    assigned[u] = match
                    notes.append(f"keeping promise to {m.country_name(country)}: {match.describe(s)}")
                    break
        return assigned, claimed, notes, set(assigned), unresolved

    def plan_movement(self) -> Plan:
        s, m = self.s, self.m
        units = s.my_units
        options = {u: unit_options(s, u) for u in units}

        # 1. Orders and supports we promised come first. A promised order is never changed by a later step.
        assigned, claimed, notes, fixed, _ = self.promises(units, options)

        # 2. Greedy holds and moves
        scored = []
        for u in units:
            if u in assigned:
                continue
            for o in options[u]:
                if o.type in ("Hold", "Move"):
                    scored.append((self._score(u, o), u, o))
        scored.sort(key=lambda x: -x[0])
        for _, u, o in scored:
            if u in assigned:
                continue
            if o.type == "Move":
                p = m.parent(o.to)
                if p in claimed:
                    continue
                own = s.unit_at(p)
                if own and own.country == s.me:
                    # only into a space our own unit is leaving, and not by swapping places with it (that bounces)
                    if own not in assigned or assigned[own].type != "Move" or \
                            m.parent(assigned[own].to) == m.parent(u.terr):
                        continue
                claimed.add(p)
            else:
                claimed.add(m.parent(u.terr))
            assigned[u] = o
        for u in units:
            assigned.setdefault(u, Order("Hold", terr=u.terr, unit_type=u.type, country=u.country))

        # 3. Supports: back attacks that face resistance, then defend threatened centres
        self._add_supports(units, options, assigned, claimed, notes, fixed)

        # 4. Convoys: a convoyed move needs every fleet on its path ordered to convoy
        for u, o in list(assigned.items()):
            if o.type == "Move" and o.via_convoy:
                fleets = [v for v in units if v.terr in o.convoy_path[1:]]
                convoy_orders = {}
                for f in fleets:
                    c = next((x for x in options[f] if x.type == "Convoy" and x.frm == m.parent(u.terr)
                              and x.to == o.to and x.convoy_path == o.convoy_path), None)
                    if c is None or (f in fixed and assigned[f] != c):
                        break           # a fleet we promised something else to is not free to convoy
                    convoy_orders[f] = c
                if len(convoy_orders) == len(fleets):
                    assigned.update(convoy_orders)
                elif u not in fixed:
                    assigned[u] = Order("Hold", terr=u.terr, unit_type=u.type, country=u.country)

        broken = []
        for po in self.rel.promised_orders:
            u = next((u for u in units if m.parent(u.terr) == po.unit), None)
            if u is None or not keeps(s, assigned[u], po):
                broken.append(f"{m.country_name(po.country)} asked for {po.action} by our unit in {m.name(po.unit)}"
                              + (f" (\"{po.source}\")" if po.source else "")
                              + (f": we order {assigned[u].describe(s)}" if u else ": we have no unit there"))
        wanted = {m.parent(o.to) for o in assigned.values() if o.type == "Move"}
        return Plan(orders=[assigned[u] for u in units], notes=notes, wanted=wanted, broken=broken)

    # ------------------------------------------------------------------ retreats
    def plan_retreats(self) -> Plan:
        s, m = self.s, self.m
        orders, taken = [], set()
        for u in s.my_retreating_units:
            best, best_score = None, -1e9
            for o in retreat_options(s, u):
                if o.type == "Disband":
                    score = -2.0
                else:
                    p = m.parent(o.to)
                    if p in taken:
                        continue
                    score = self.proximity(u.type, o.to) + self.sc_value(p)
                    if m.terr[p].supply and s.sc_owner.get(p) == s.me:
                        score += 4.0
                if score > best_score:
                    best, best_score = o, score
            if best.type == "Retreat":
                taken.add(m.parent(best.to))
            orders.append(best)
        return Plan(orders=orders)

    # ------------------------------------------------------------------ builds
    def plan_builds(self) -> Plan:
        s, m = self.s, self.m
        n = build_count(s)
        if n > 0:
            sites = build_sites(s)
            fleets = sum(1 for u in s.my_units if u.type == "Fleet")
            armies = len(s.my_units) - fleets
            choices = []
            for site in sites:
                best, best_score = None, -1e9
                for o in build_options(s, site):
                    score = self.proximity(o.unit_type, o.to)
                    if o.unit_type == "Fleet":
                        score += 2.0 if fleets < armies / 2 else 0.0
                        if m.country_name(s.me) == "England":
                            score += 4.0
                    else:
                        score += 1.0 if armies <= fleets else 0.0
                    if score > best_score:
                        best, best_score = o, score
                if best:
                    choices.append((best_score + 3.0 * len(self.threats(site)), best))
            choices.sort(key=lambda x: -x[0])
            orders = [o for _, o in choices[:n]]
            if len(orders) < n:
                orders.append(wait_order())
            return Plan(orders=orders)
        if n < 0:
            opts = destroy_options(s)

            def keep_value(o: Order) -> float:
                unit = s.unit_at(o.to)
                v = self.proximity(unit.type, unit.terr) if unit else 0.0
                if m.terr[o.to].supply and self.threats(o.to):
                    v += 6.0
                return v
            opts.sort(key=keep_value)
            return Plan(orders=opts[:-n])
        return Plan(orders=[])

    # ------------------------------------------------------------------ entry point
    def plan(self) -> Plan:
        if self.s.phase == "Diplomacy":
            return self.plan_movement()
        if self.s.phase == "Retreats":
            return self.plan_retreats()
        if self.s.phase == "Builds":
            return self.plan_builds()
        return Plan(orders=[])


def neutral_centres_nearby(state: GameState, radius: int = 3) -> int:
    """Unowned supply centres within `radius` moves of any of our units."""
    m = state.map
    count = 0
    for sc in m.supply_centers:
        if sc in state.sc_owner:
            continue
        if any(m.distances(u.type, u.terr).get(sc, 99) <= radius for u in state.my_units):
            count += 1
    return count


def choose_target(state: GameState, relations: Relations, grudges: bool = True, current: int | None = None,
                  stickiness: float = 2.0) -> int | None:
    """The neighbour to expand against: the weakest nearby power with the most centres next to our units, among
    those we have no pact with and weren't told to leave alone. Once the neutral centres near us are gone, a power
    we're only at peace with (not allied to) can become the target too: we won't attack while the pact lasts, but
    we won't renew it either. With `grudges` (the persona's holds_grudges), powers that attacked us come first.
    `current`, our present target, is kept unless another power scores `stickiness` more, so goals don't flip
    every year."""
    best, best_score = None, -1e9
    me = state.me
    allow_peaceful = neutral_centres_nearby(state) == 0
    for c in state.neighbours_of(me):
        if c == me or c == 0 or c not in state.members:
            continue
        enemy = grudges and c in relations.enemies
        if not enemy and (c in relations.allies or (c in relations.peace and not allow_peaceful)):
            continue
        if c in relations.spared or (relations.exclusive and c not in relations.attack):
            continue
        their_scs_near = 0
        for t, owner in state.sc_owner.items():
            if owner == c and any(state.map.parent(u.terr) in state.map.neighbours(t) | {t}
                                  for u in state.my_units):
                their_scs_near += 1
        score = their_scs_near * 2 - state.sc_count(c) + (10 if enemy else 0) + (stickiness if c == current else 0)
        if score > best_score:
            best, best_score = c, score
    return best


def aim_ok(state: GameState, relations: Relations, sc: int) -> bool:
    """Whether a centre is one we could go for: not ours, not in a zone we keep empty, not a spared power's."""
    owner = state.sc_owner.get(sc)
    return owner != state.me and sc not in relations.dmz and (owner is None or not relations.spare(owner))


def choose_aims(state: GameState, relations: Relations, skip: set[int] = frozenset(), limit: int = 3) -> list[int]:
    """Centres to go for this year: unowned ones and the target's, within two moves of our units, nearest (then
    unowned) first. `skip` are centres a player told us to forget."""
    m = state.map
    found = []
    for sc in m.supply_centers:
        owner = state.sc_owner.get(sc)
        if sc in skip or not aim_ok(state, relations, sc) or owner not in (None, relations.target):
            continue
        d = min((m.distances(u.type, u.terr).get(sc, 99) for u in state.my_units), default=99)
        if d <= 2:
            found.append((d, owner is not None, m.name(sc), sc))
    return [sc for *_, sc in sorted(found)[:limit]]
