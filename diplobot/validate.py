"""Check our rules against a live server: submit every option we can generate and see that the server keeps it.

The server silently drops invalid orders from game/orders, so an option missing from the order list it returns
means our rules disagree with webDiplomacy's. This overwrites the account's orders for the current phase (saved, not
ready), so use it on a test game.
"""
from __future__ import annotations

from .api import WebDipClient
from .bot import _same
from .loader import load_game
from .orders import build_options, build_sites, destroy_options, retreat_options, unit_options


def validate_game(client: WebDipClient, game_id: int, limit: int = 0, echo=print) -> tuple[int, int]:
    lg = load_game(client, game_id)
    s = lg.state
    if not s.me:
        return 0, 0   # not a member of this game
    echo(f"== {s.map.country_name(s.me)} ({s.turn_text} {s.phase})")
    slots = s.order_slots
    if s.phase == "Diplomacy":
        groups = [unit_options(s, u) for u in s.my_units]
    elif s.phase == "Retreats":
        groups = [retreat_options(s, u) for u in s.my_retreating_units]
    elif s.phase == "Builds":
        groups = []
        if any(str(sl.get("type", "")).startswith("Build") or sl.get("type") == "Wait" for sl in slots):
            groups += [build_options(s, site) for site in build_sites(s)]
        if any(sl.get("type") == "Destroy" for sl in slots):
            groups.append(destroy_options(s))
    else:
        groups = []
    total = failed = 0
    for opts in groups:
        for o in opts[:limit] if limit else opts:
            total += 1
            try:
                returned = client.submit_orders(s.game_id, s.turn, s.phase, s.me, [o.to_api()], ready=False)
            except Exception as exc:  # noqa: BLE001
                returned = []
                echo(f"   ERROR {o.describe(s)}: {exc}")
            if not any(_same(o, r) for r in returned):
                failed += 1
                echo(f"   REJECTED {o.describe(s)}  {o.to_api()}")
    echo(f"   {total - failed}/{total} accepted")
    return total, failed
