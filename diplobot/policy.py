"""Planning with the policy network (policy/server.py).

The network chooses orders the way strong human players would in a game without press. Diplomacy adds what the
network can't know about, and that goes in as hard constraints: for each of our units the bot sends the exact list
of orders it may be given, and the service deletes every other candidate before the network decodes.

* A unit we promised an order to (a move, hold, support or convoy a player asked for, which is how the obedient
  persona obeys) may only be given that order; one we promised would leave may only move out, and not into the
  places it was told to avoid. The network plays the rest of our units around them.
* No unit enters territory we agreed to keep empty, and one standing in it must move out (or hold, if it can't).
* No unit moves, or supports a move, into the units or supply centres of a power we're sparing: anyone we're at
  peace or allied with, told to leave alone, or not named in an "attack only ..." goal.
* A unit standing on a place we were told to defend stays there (holding or supporting).
* Every allowed order comes from orders.py's generators, so the network can only choose orders the server accepts.

Softer goals choose among the network's samples, as a bonus on each sample's log-probability: a move someone
promised to support, attacks on a power we were told to attack, moving into (or sitting on) a place we were told to
take, and moving into an empty place we were told to defend. The bot's own goals (the power it expands against
and the centres it goes for) get a smaller bonus, so a player's goals outweigh them. With any of those in play the
network draws more samples, more widely, so there is something to choose from.

There is no fallback: if the service is down, the map isn't Classic, or the network's answer can't be played, this
raises PolicyError, the bot logs it and submits nothing for that game until the next poll tries again. Which
planner a bot uses is configuration (`planner` in the config, per bot or for all of them).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import requests

from .config import PLANNERS
from .dipnet import DipNetMap, game_json, match, to_dipnet, unit_of
from .orders import (Order, build_count, build_options, build_sites, destroy_options, retreat_options,
                     unit_options, wait_order)
from .state import GameState, Unit
from .strategy import Plan, Planner, Relations, keeps

log = logging.getLogger("diplobot.policy")


class PolicyError(Exception):
    pass


@dataclass
class PolicySettings:
    samples: int = 8              # order sets drawn per decision; the most likely (after bonuses) is played
    temperature: float = 0.5
    # When goals or offered supports give bonuses to choose by, draw more and wider (the network is very sure of
    # itself: at the usual settings an attack it wasn't going to make never comes up). Log-probabilities don't
    # depend on the sampling temperature, so samples stay comparable.
    goal_samples: int = 64
    goal_temperature: float = 1.0
    goal_top_p: float = 1.0
    offered_support_bonus: float = 1.0   # log-probability credit per move someone promised to support
    goal_bonus: float = 3.0              # per order that works towards an attack, take or defend goal
    own_goal_bonus: float = 1.0          # per order that works towards one of the bot's own goals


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
                 settings: PolicySettings | None = None, seed: int | None = None):
        self.s = state
        self.rel = relations or Relations()
        self.client = client
        self.settings = settings or PolicySettings()
        self.seed = seed        # the network samples; the same seed gives the same plan (e.g. a preview, then orders)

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
    def _ask(self, dm: DipNetMap, allowed: list[Order], wide: bool = False) -> dict:
        s = self.s
        texts = []
        for o in allowed:
            t = to_dipnet(dm, s, o)
            if t is None:
                raise PolicyError(f"can't express {o.describe(s)} for the policy network")
            texts.append(t)
        st = self.settings
        payload = {"game": game_json(dm, s), "power": dm.power_of[s.me], "allowed": sorted(set(texts)),
                   "samples": st.goal_samples if wide else st.samples,
                   "temperature": st.goal_temperature if wide else st.temperature,
                   "top_p": st.goal_top_p if wide else 0.95}
        if self.seed is not None:
            payload["seed"] = self.seed % (2 ** 62)
        return self.client.plan(payload)

    def _spared_ground(self) -> set[int]:
        """Parent ids of the units and supply centres of powers we won't attack (Relations.spare)."""
        s, m = self.s, self.s.map
        out = {m.parent(u.terr) for u in s.units if not u.retreating and u.country != s.me
               and self.rel.spare(u.country)}
        out |= {t for t, c in s.sc_owner.items() if c != s.me and self.rel.spare(c)}
        return out

    def _ours_already(self, p: int) -> bool:
        """A place we were asked to take that we hold: a centre we own, or anywhere else our unit stands."""
        s = self.s
        if s.map.terr[p].supply:
            return s.sc_owner.get(p) == s.me
        u = s.unit_at(p)
        return bool(u and u.country == s.me)

    def _match(self, dm: DipNetMap, text: str, options: list[Order]) -> Order:
        o = match(dm, text, options)
        if o is None:
            raise PolicyError(f"the policy network chose {text!r}, which isn't one of the allowed orders")
        return o

    # ------------------------------------------------------------------ movement
    def _movement(self, dm: DipNetMap) -> Plan:
        s, m, rel = self.s, self.s.map, self.rel
        units = s.my_units
        options = {u: unit_options(s, u) for u in units}
        promised, claimed, notes, _, leaving = Planner(s, rel).promises(units, options, resolve_leave=False)
        dmz, defend = set(rel.dmz), set(rel.defend)
        spared = self._spared_ground()

        def permitted(u: Unit, o: Order) -> bool:
            here = m.parent(u.terr)
            if o.type == "Move" and m.parent(o.to) in dmz | spared:
                return False
            if o.type == "Support move" and m.parent(o.to) in spared:
                return False
            if here in dmz and o.type != "Move":
                return False
            if here in defend and here not in dmz and o.type == "Move":
                return False
            return True

        allowed: dict[Unit, list[Order]] = {}
        for u in units:
            hold = [Order("Hold", terr=u.terr, unit_type=u.type, country=u.country)]
            leave = next((po for po, lu in leaving if lu is u), None)
            if u in promised:
                allowed[u] = [promised[u]]          # a promise beats a pact
            elif leave is not None:
                outs = [o for o in options[u] if keeps(s, o, leave)]
                # keep out of the spaces our other promised orders take, and of pacts, where that leaves a way out
                allowed[u] = [o for o in outs if m.parent(o.to) not in claimed and permitted(u, o)] \
                    or [o for o in outs if m.parent(o.to) not in claimed] or outs or hold
            else:
                allowed[u] = [o for o in options[u] if permitted(u, o)] or hold

        offered = {(frm, to) for _, frm, to in rel.offered_supports}
        attacked = {m.parent(x.terr) for x in s.units if not x.retreating and x.country in rel.attack}
        attacked |= {t for t, c in s.sc_owner.items() if c in rel.attack}
        take = {p for p in rel.take if not self._ours_already(p)}
        # our own goals, where a player's goal doesn't already cover them (and never on spared ground)
        own = set(rel.aims)
        if rel.target is not None:
            own |= {m.parent(x.terr) for x in s.units if not x.retreating and x.country == rel.target}
            own |= {t for t, c in s.sc_owner.items() if c == rel.target}
        own = {p for p in own if not self._ours_already(p)} - attacked - take - spared - dmz
        soft = bool(offered or attacked or take or defend or own)

        def bonus(orders: dict[Unit, Order]) -> float:
            b = 0.0
            for u, o in orders.items():
                here = m.parent(u.terr)
                to = m.parent(o.to) if o.to is not None else None
                if o.type == "Move" and (here, to) in offered:
                    b += self.settings.offered_support_bonus
                if o.type in ("Move", "Support move") and to in attacked:
                    b += self.settings.goal_bonus
                if (o.type in ("Move", "Support move") and to in take) or (o.type != "Move" and here in take):
                    b += self.settings.goal_bonus
                if o.type in ("Move", "Support move") and to in own:
                    b += self.settings.own_goal_bonus
                if (o.type == "Move" and to in defend and s.unit_at(to) is None) or \
                        (o.type == "Support hold" and to in defend):
                    b += self.settings.goal_bonus
            return b

        resp = self._ask(dm, [o for opts in allowed.values() for o in opts], wide=soft)
        best, best_value, best_texts = None, None, None
        for sample in resp["samples"]:
            orders: dict[Unit, Order] = {}
            for text in sample["orders"]:
                u = unit_of(dm, s, text)
                if u is None or u in orders:
                    raise PolicyError(f"the policy network's order {text!r} isn't for one of our units")
                orders[u] = self._match(dm, text, allowed[u])
            missing = [s.unit_label(u) for u in units if u not in orders]
            if missing:
                raise PolicyError(f"the policy network gave no order for {', '.join(missing)}")
            value = sample["logprob"] + bonus(orders)
            if best_value is None or value > best_value:
                best, best_value, best_texts = orders, value, sample["orders"]
        notes.append("policy network: " + ", ".join(best_texts))
        plan_orders = [best[u] for u in units]
        broken = []
        for po in rel.promised_orders:
            u = next((u for u in units if m.parent(u.terr) == po.unit), None)
            if u is None or not keeps(s, best[u], po):
                broken.append(f"{m.country_name(po.country)} asked for {po.action} by our unit in {m.name(po.unit)}"
                              + (f" (\"{po.source}\")" if po.source else "")
                              + (f": we order {best[u].describe(s)}" if u else ": we have no unit there"))
        wanted = {m.parent(o.to) for o in plan_orders if o.type == "Move"}
        return Plan(orders=plan_orders, notes=notes, wanted=wanted, broken=broken)

    # ------------------------------------------------------------------ retreats
    def _retreats(self, dm: DipNetMap) -> Plan:
        s, m = self.s, self.s.map
        units = s.my_retreating_units
        if not units:
            return Plan(orders=[])
        blocked = set(self.rel.dmz) | self._spared_ground()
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
        return PolicyPlanner(state, relations, client, settings=settings, seed=seed)
    raise ValueError(f"unknown planner {kind!r}; expected one of {', '.join(PLANNERS)}")
