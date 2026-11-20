"""Planning with the policy network (policy/server.py).

The network chooses orders the way strong human players would in a game without press. Diplomacy adds what the
network can't know about, and that goes in as hard constraints: for each of our units the bot sends the exact list
of orders it may be given, and the service deletes every other candidate before the network decodes.

* A unit we promised an order to (a support, or a move or hold a player asked for, which is all the obedient
  persona needs) may only be given that order; the network plays the rest of our units around it.
* No unit enters territory we agreed to keep empty, and one standing in it must move out (or hold, if it can't).
* No unit moves, or supports a move, into the units or supply centres of anyone we're at peace or allied with.
* Every allowed order comes from orders.py's generators, so the network can only choose orders the server accepts.
* Among the network's samples, one making a move someone promised to support counts for a little more.

There is no fallback: if the service is down, the map isn't Classic, or the network's answer can't be played, this
raises PolicyError, the bot logs it and submits nothing for that game until the next poll tries again. Which
planner a bot uses is configuration (`planner` in the config, per bot or for all of them).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import requests

from .config import PLANNERS
from .dipnet import DipNetMap, game_json, match, parse, to_dipnet, unit_of
from .orders import (Order, build_count, build_options, build_sites, destroy_options, retreat_options,
                     unit_options, wait_order)
from .state import GameState, Unit
from .strategy import Plan, Planner, Relations

log = logging.getLogger("diplobot.policy")


class PolicyError(Exception):
    pass


@dataclass
class PolicySettings:
    samples: int = 8              # order sets drawn per decision; the most likely (after bonuses) is played
    temperature: float = 0.5
    offered_support_bonus: float = 1.0   # log-probability credit per move someone promised to support


class PolicyClient:
    def __init__(self, url: str, timeout: float = 10.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def health(self) -> str | None:
        """The model the service runs, or None if it isn't answering."""
        try:
            r = self.session.get(f"{self.url}/health", timeout=self.timeout)
            return r.json().get("model") if r.status_code == 200 else None
        except (requests.RequestException, ValueError):
            return None

    def plan(self, payload: dict) -> dict:
        try:
            r = self.session.post(f"{self.url}/plan", json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise PolicyError(f"policy service at {self.url} unreachable: {exc}") from exc
        if r.status_code != 200:
            try:
                detail = r.json().get("error", r.text)
            except ValueError:
                detail = r.text
            raise PolicyError(f"policy service error {r.status_code}: {str(detail)[:500]}")
        data = r.json()
        if not data.get("samples"):
            raise PolicyError("policy service returned no orders")
        return data


class PolicyPlanner:
    """Same interface as strategy.Planner: plan() -> Plan."""

    def __init__(self, state: GameState, relations: Relations | None, client: PolicyClient,
                 settings: PolicySettings | None = None):
        self.s = state
        self.rel = relations or Relations()
        self.client = client
        self.settings = settings or PolicySettings()

    def plan(self) -> Plan:
        s = self.s
        if not DipNetMap.supports(s.map):
            raise PolicyError(f"the policy network only plays the Classic map, not {s.map.variant_name}")
        dm = DipNetMap(s.map)
        if s.phase == "Diplomacy":
            return self._movement(dm)
        if s.phase == "Retreats":
            return self._retreats(dm)
        if s.phase == "Builds":
            return self._builds(dm)
        return Plan(orders=[])

    # ------------------------------------------------------------------ helpers
    def _ask(self, dm: DipNetMap, allowed: list[Order]) -> dict:
        s = self.s
        texts = []
        for o in allowed:
            t = to_dipnet(dm, s, o)
            if t is None:
                raise PolicyError(f"can't express {o.describe(s)} for the policy network")
            texts.append(t)
        payload = {"game": game_json(dm, s), "power": dm.power_of[s.me], "allowed": sorted(set(texts)),
                   "samples": self.settings.samples, "temperature": self.settings.temperature}
        return self.client.plan(payload)

    def _friendly_ground(self) -> set[int]:
        """Parent ids of friendly units and friendly supply centres: not to be attacked."""
        s, m = self.s, self.s.map
        out = {m.parent(u.terr) for u in s.units if not u.retreating and u.country != s.me
               and self.rel.friendly(u.country)}
        out |= {t for t, c in s.sc_owner.items() if c != s.me and self.rel.friendly(c)}
        return out

    def _match(self, dm: DipNetMap, text: str, options: list[Order]) -> Order:
        o = match(dm, text, options)
        if o is None:
            raise PolicyError(f"the policy network chose {text!r}, which isn't one of the allowed orders")
        return o

    # ------------------------------------------------------------------ movement
    def _movement(self, dm: DipNetMap) -> Plan:
        s, m = self.s, self.s.map
        units = s.my_units
        options = {u: unit_options(s, u) for u in units}
        promised, _, notes, _ = Planner(s, self.rel).promises(units, options)
        dmz = set(self.rel.dmz)
        friendly = self._friendly_ground()

        def permitted(u: Unit, o: Order) -> bool:
            if o.type == "Move" and m.parent(o.to) in dmz | friendly:
                return False
            if o.type == "Support move" and m.parent(o.to) in friendly:
                return False
            if m.parent(u.terr) in dmz and o.type != "Move":
                return False
            return True

        allowed: dict[Unit, list[Order]] = {}
        for u in units:
            if u in promised:
                allowed[u] = [promised[u]]      # a promise beats a pact
            else:
                allowed[u] = [o for o in options[u] if permitted(u, o)] or \
                    [Order("Hold", terr=u.terr, unit_type=u.type, country=u.country)]
        resp = self._ask(dm, [o for opts in allowed.values() for o in opts])

        offered = {(frm, to) for _, frm, to in self.rel.offered_supports}

        def value(sample: dict) -> float:
            bonus = 0.0
            for text in sample["orders"]:
                p = parse(text)
                if p and p.kind == "-" and p.loc in dm.tid_of and p.to in dm.tid_of and \
                        (m.parent(dm.tid_of[p.loc]), m.parent(dm.tid_of[p.to])) in offered:
                    bonus += self.settings.offered_support_bonus
            return sample["logprob"] + bonus

        best = max(resp["samples"], key=value)
        assigned: dict[Unit, Order] = {}
        for text in best["orders"]:
            u = unit_of(dm, s, text)
            if u is None or u in assigned:
                raise PolicyError(f"the policy network's order {text!r} isn't for one of our units")
            assigned[u] = self._match(dm, text, allowed[u])
        missing = [s.unit_label(u) for u in units if u not in assigned]
        if missing:
            raise PolicyError(f"the policy network gave no order for {', '.join(missing)}")
        notes.append("policy network: " + ", ".join(best["orders"]))
        orders = [assigned[u] for u in units]
        wanted = {m.parent(o.to) for o in orders if o.type == "Move"}
        return Plan(orders=orders, notes=notes, wanted=wanted)

    # ------------------------------------------------------------------ retreats
    def _retreats(self, dm: DipNetMap) -> Plan:
        s, m = self.s, self.s.map
        units = s.my_retreating_units
        if not units:
            return Plan(orders=[])
        blocked = set(self.rel.dmz) | self._friendly_ground()
        allowed = {u: [o for o in retreat_options(s, u) if o.type == "Disband" or m.parent(o.to) not in blocked]
                   for u in units}
        resp = self._ask(dm, [o for opts in allowed.values() for o in opts])
        texts = resp["samples"][0]["orders"]
        chosen: dict[Unit, Order] = {}
        for text in texts:
            u = unit_of(dm, s, text)
            if u not in allowed or u in chosen:
                raise PolicyError(f"the policy network's retreat {text!r} isn't for one of our dislodged units")
            chosen[u] = self._match(dm, text, allowed[u])
        missing = [s.unit_label(u) for u in units if u not in chosen]
        if missing:
            raise PolicyError(f"the policy network gave no retreat for {', '.join(missing)}")
        return Plan(orders=[chosen[u] for u in units], notes=["policy network: " + ", ".join(texts)])

    # ------------------------------------------------------------------ builds
    def _builds(self, dm: DipNetMap) -> Plan:
        s = self.s
        n = build_count(s)
        if n == 0:
            return Plan(orders=[])
        if n > 0:
            opts = [o for site in build_sites(s) for o in build_options(s, site)]
            if not opts:
                return Plan(orders=[wait_order()] * n, notes=["no free home centre to build in"])
        else:
            opts = destroy_options(s)
        resp = self._ask(dm, opts)
        texts = resp["samples"][0]["orders"]
        orders = [self._match(dm, t, opts) for t in texts]
        sites = [s.map.parent(o.to) for o in orders]
        if len(set(sites)) != len(sites):
            raise PolicyError(f"the policy network chose the same place twice: {texts}")
        if n > 0:
            if len(orders) > n:
                raise PolicyError(f"the policy network chose {len(orders)} builds; we have {n}")
            orders += [wait_order()] * (n - len(orders))   # it may leave builds unused, as players can
        elif len(orders) != -n:
            raise PolicyError(f"the policy network chose {len(orders)} units to destroy; we must destroy {-n}")
        return Plan(orders=orders, notes=["policy network: " + ", ".join(texts)])


def make_planner(kind: str, state: GameState, relations: Relations, seed: int | None,
                 client: PolicyClient | None = None, settings: PolicySettings | None = None):
    """The planner a bot is configured with: "policy" (needs a client) or "heuristic"."""
    if kind == "heuristic":
        return Planner(state, relations, seed=seed)
    if kind == "policy":
        if client is None:
            raise PolicyError("this bot uses the policy planner but no policy service is configured ([policy] url)")
        return PolicyPlanner(state, relations, client, settings=settings)
    raise ValueError(f"unknown planner {kind!r}; expected one of {', '.join(PLANNERS)}")
