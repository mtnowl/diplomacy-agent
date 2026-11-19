"""Builds a GameState for one game from game/playercontext and the files it points at."""
from __future__ import annotations

import html
from dataclasses import dataclass

from .api import WebDipClient
from .mapdata import GameMap
from .state import GameState

_maps: dict[str, GameMap] = {}


@dataclass
class LoadedGame:
    state: GameState
    context: dict
    messages_json: dict


def load_map(client: WebDipClient, ref: dict) -> GameMap:
    key = f"{ref['url']}@{ref.get('version')}"
    if key not in _maps:
        _maps[key] = GameMap(client.fetch_file(ref))
    return _maps[key]


def load_game(client: WebDipClient, game_id: int, messages_since: int | None = None,
              message_turns: int | None = 1) -> LoadedGame:
    ctx = client.player_context(game_id, orders=True, messages=True, messages_since=messages_since,
                                message_turns=message_turns)
    files = ctx["files"]
    gmap = load_map(client, files["variant"])
    game_json = client.fetch_file(files["game"])
    history_json = client.fetch_file(files["history"])
    # The files are rewritten one after another after a process, so for a moment they can trail the context
    if (game_json.get("turn"), game_json.get("phase")) != (ctx["game"]["turn"], ctx["game"]["phase"]):
        ctx = client.player_context(game_id, orders=True, messages=True, messages_since=messages_since,
                                    message_turns=message_turns)
        files = ctx["files"]
        game_json = client.fetch_file(files["game"])
        history_json = client.fetch_file(files["history"])
    try:
        messages_json = client.fetch_file(files["messages"])
    except Exception:  # global messages are a nicety; never fail a turn over them
        messages_json = {"messages": []}
    try:
        status_json = client.fetch_file(files["status"])
    except Exception:  # only used to ready up early when the humans are; the timer still covers it
        status_json = {}
    state = GameState.build(gmap, game_json, ctx, history_json, status_json)
    return LoadedGame(state=state, context=ctx, messages_json=messages_json)


def clean_text(message: str) -> str:
    """Messages are stored HTML-escaped, with <br /> for new lines."""
    text = message.replace("<br />", "\n").replace("<br/>", "\n").replace("<br>", "\n")
    return html.unescape(text).strip()
