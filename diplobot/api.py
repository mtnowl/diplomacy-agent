"""Client for webDiplomacy's bot API (api.php) and its public game files.

Reads: the list and single-game forms of game/playercontext, and the static JSON files it points at (variant, game,
status, history, messages), fetched as <site>/<url>?v=<version> and cached by version.
Writes: game/orders, game/sendmessage, game/setvote. See api/README.md in the webDiplomacy checkout.
"""
from __future__ import annotations

import logging
import time

import requests

log = logging.getLogger(__name__)


class WebDipError(Exception):
    def __init__(self, status: int, message: str, route: str):
        super().__init__(f"{route}: HTTP {status}: {message}")
        self.status = status
        self.message = message
        self.route = route


class WebDipClient:
    def __init__(self, base_url: str, api_key: str, timeout: float = 30.0, retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.retries = retries
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.session.headers["User-Agent"] = "diplobot/0.1"
        self._file_cache: dict[str, tuple[str, dict]] = {}   # url -> (version, data)

    # ------------------------------------------------------------------ transport
    def _request(self, method: str, route: str, params: dict | None = None, body: dict | None = None):
        url = f"{self.base_url}/api.php"
        q = {"route": route, **(params or {})}
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = self.session.request(method, url, params=q, json=body, timeout=self.timeout)
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code >= 500 or resp.status_code == 429:
                # deadlocks and lock waits surface as 500s; they're worth a retry
                last_exc = WebDipError(resp.status_code, resp.text.strip()[:500], route)
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code != 200:
                raise WebDipError(resp.status_code, resp.text.strip()[:500], route)
            if not resp.text.strip():
                # api.php dies silently on an unknown API key
                raise WebDipError(401, "empty response (is the API key right?)", route)
            try:
                return resp.json()
            except ValueError:
                return resp.text
        assert last_exc is not None
        raise last_exc

    # ------------------------------------------------------------------ reads
    def list_games(self) -> list[dict]:
        return self._request("GET", "game/playercontext").get("games", [])

    def player_context(self, game_id: int, orders: bool = True, messages: bool = True,
                       messages_since: int | None = None, message_turns: int | None = None) -> dict:
        params: dict = {"gameID": game_id}
        if orders:
            params["orders"] = 1
        if messages:
            params["messages"] = 1
        if messages_since is not None:
            params["messagesSince"] = messages_since
        if message_turns is not None:
            params["messageTurns"] = message_turns
        return self._request("GET", "game/playercontext", params=params)

    def fetch_file(self, ref: dict) -> dict:
        """Fetch one of the files named in a playercontext 'files' block, reusing the cached copy if unchanged."""
        url, version = ref["url"], ref.get("version")
        cached = self._file_cache.get(url)
        if cached and version and cached[0] == version:
            return cached[1]
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = self.session.get(f"{self.base_url}/{url}", params={"v": version or int(time.time())},
                                        timeout=self.timeout)
                if resp.status_code == 404:
                    # not written yet: gamefile.php writes it and redirects
                    file_name = url.rsplit("/", 1)[-1].split(".")[0].split("-")[0]
                    game_id = url.rstrip("/").split("/")[-2] if "cache/games" in url else None
                    if game_id:
                        resp = self.session.get(f"{self.base_url}/gamefile.php",
                                                params={"gameID": game_id, "file": file_name}, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                if version:
                    self._file_cache[url] = (version, data)
                return data
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                time.sleep(1.0 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    # ------------------------------------------------------------------ writes
    def submit_orders(self, game_id: int, turn: int, phase: str, country_id: int, orders: list[dict],
                      ready: bool) -> list[dict]:
        body = {"gameID": game_id, "turn": turn, "phase": phase, "countryID": country_id,
                "orders": orders, "ready": "Yes" if ready else "No"}
        result = self._request("POST", "game/orders", body=body)
        return result if isinstance(result, list) else []

    def send_message(self, game_id: int, country_id: int, to_country_id: int, message: str) -> dict:
        body = {"gameID": game_id, "countryID": country_id, "toCountryID": to_country_id, "message": message}
        return self._request("POST", "game/sendmessage", body=body)

    def set_vote(self, game_id: int, country_id: int, vote: str, on: bool) -> object:
        body = {"gameID": game_id, "countryID": country_id, "vote": vote, "voteOn": "Yes" if on else "No"}
        return self._request("POST", "game/setvote", body=body)
