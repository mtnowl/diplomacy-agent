"""Helpers for a local webDiplomacy docker stack (the one started with `docker compose --profile core up -d`).

They talk to the stack's containers directly: SQL through the MariaDB container to create bot accounts and API
keys, and a small PHP script (tools/wd_local.php) through the php-fpm container to create games. None of this is
needed to *play*: a bot only needs the site URL and an API key. It is here so a fresh dev stack can be set up with
one command.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent / "tools"
HELPER_PHP = TOOLS / "wd_local.php"
INIT_PHP = TOOLS / "wd_init.php"


@dataclass
class LocalStack:
    db_container: str = "webdiplomacy-db"
    php_container: str = "webdiplomacy-php-fpm-1"
    db_user: str = "webdiplomacy"
    db_password: str = "mypassword123"
    db_name: str = "webdiplomacy"
    # Set to reach the database over the network with a local mysql client instead of `docker exec` (what the
    # bots container in compose.yml does: db_host="mariadb")
    db_host: str | None = None

    # ---------------------------------------------------------------- SQL
    def sql(self, query: str) -> list[list[str]]:
        """Run SQL in the database; returns rows of tab-separated columns."""
        client = ["mysql", f"-u{self.db_user}", self.db_name, "-N", "-B"]
        if self.db_host:
            # MariaDB 11 clients (Debian 13, which python:3.12-slim is built on) require TLS by default, and
            # webDiplomacy's MariaDB 10.6 doesn't offer it; --skip-ssl is understood by old and new clients alike
            cmd = client + [f"-h{self.db_host}", "--skip-ssl"]
        else:
            cmd = ["docker", "exec", "-i", "-e", "MYSQL_PWD", self.db_container] + client
        proc = subprocess.run(cmd, input=query, capture_output=True, text=True, timeout=60,
                              env={**os.environ, "MYSQL_PWD": self.db_password})
        if proc.returncode != 0:
            raise RuntimeError(f"SQL failed: {proc.stderr.strip()}")
        return [line.split("\t") for line in proc.stdout.splitlines() if line]

    # ---------------------------------------------------------------- processing
    def start_processing(self) -> None:
        """Let the gamemaster process games.

        On a fresh install LastProcessTime is 0, which the gamemaster treats as "down for more than
        downtimeTriggerMinutes" and refuses to process anything until an admin clicks "Continue processing now".
        The same happens whenever the stack has been stopped for a while. This is that click.
        Note: it also closes the "first visitor to gamemaster.php?gameMasterSecret= becomes admin" path, so use
        make_admin() for that instead.
        """
        self.sql("UPDATE wD_Misc SET value = UNIX_TIMESTAMP() WHERE Name = 'LastProcessTime';")

    def init_site(self, player: tuple[str, str] | None = None) -> str:
        """Run tools/wd_init.php in the php-fpm container: enable processing, fill wD_VariantInfo and, if given,
        create a (username, password) account to log on with. Returns its output."""
        args = {"waitSeconds": 600}
        if player:
            args["player"] = {"name": player[0], "password": player[1]}
        proc = subprocess.run(
            ["docker", "exec", "-i", "-w", "/application", self.php_container, "php", "--", json.dumps(args)],
            input=INIT_PHP.read_text(), capture_output=True, text=True, timeout=660,
        )
        if proc.returncode != 0 or "OK" not in proc.stdout.splitlines():
            raise RuntimeError(f"wd_init.php failed: {proc.stdout.strip()[-800:]} {proc.stderr.strip()[-800:]}")
        return proc.stdout

    def make_admin(self, username: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_ .-]{1,30}", username):
            raise ValueError(f"Bad username {username!r}")
        rows = self.sql(f"SELECT id FROM wD_Users WHERE username = '{username}';")
        if not rows:
            raise ValueError(f"No user named {username!r}; register it on the site first")
        self.sql(f"UPDATE wD_Users SET type = CONCAT(type, ',Moderator,Admin') WHERE username = '{username}' "
                 "AND NOT FIND_IN_SET('Admin', type);")

    # ---------------------------------------------------------------- accounts
    def ensure_user(self, username: str, bot: bool = True) -> int:
        if not re.fullmatch(r"[A-Za-z0-9_]{1,30}", username):
            raise ValueError(f"Bad username {username!r}")
        user_type = "User,Bot" if bot else "User"
        now = int(time.time())
        self.sql(
            "INSERT IGNORE INTO wD_Users (username, email, type, timeJoined, timeLastSessionEnded, password) "
            f"VALUES ('{username}', '{username}@diplobot.local', '{user_type}', {now}, {now}, '12345678');"
        )
        rows = self.sql(f"SELECT id FROM wD_Users WHERE username = '{username}';")
        return int(rows[0][0])

    def ensure_api_key(self, user_id: int, username: str) -> str:
        rows = self.sql(f"SELECT apiKey FROM wD_ApiKeys WHERE userID = {int(user_id)} LIMIT 1;")
        if rows:
            return rows[0][0]
        key = secrets.token_hex(20)
        self.sql(
            "INSERT INTO wD_ApiKeys (apiKey, userID, username, label) "
            f"VALUES ('{key}', {int(user_id)}, '{username}', 'diplobot');"
        )
        return key

    def provision_bots(self, count: int, prefix: str = "dipgpt") -> list[dict]:
        """Create `count` bot accounts named <prefix>1.. with API keys (idempotent).

        botgamecreate.php fills full-press games with users whose type contains Bot and whose username starts with
        'dipgpt', so the default prefix makes these the bots a player gets from "Create a new game against bots"
        with full press ticked.
        """
        out = []
        for i in range(1, count + 1):
            username = f"{prefix}{i}"
            uid = self.ensure_user(username, bot=True)
            key = self.ensure_api_key(uid, username)
            out.append({"username": username, "userID": uid, "apiKey": key})
        return out

    # ---------------------------------------------------------------- games
    def create_game(self, name: str, user_ids: list[int], phase_minutes: int = 24 * 60,
                    press: str = "Regular", variant_id: int = 1,
                    countries: dict[int, int] | None = None, player_types: str | None = None) -> int:
        """Create a game with these users (countries assigned at random unless given) and start it.

        player_types defaults to MemberVsBots when a non-bot user is in the game (as botgamecreate.php does), and to
        Members for a game of bots only, which webDiplomacy would otherwise draw the moment it starts.
        """
        if player_types is None:
            ids = ",".join(str(int(u)) for u in user_ids)
            humans = self.sql(f"SELECT COUNT(*) FROM wD_Users WHERE id IN ({ids}) AND NOT FIND_IN_SET('Bot', type);")
            player_types = "MemberVsBots" if int(humans[0][0]) > 0 else "Members"
        members = [{"userID": uid, "countryID": (countries or {}).get(uid, 0)} for uid in user_ids]
        payload = json.dumps({"name": name, "variantID": variant_id, "phaseMinutes": phase_minutes,
                              "press": press, "members": members, "playerTypes": player_types})
        proc = subprocess.run(
            ["docker", "exec", "-i", "-w", "/application", self.php_container, "php", "--", payload],
            input=HELPER_PHP.read_text(), capture_output=True, text=True, timeout=120,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
        if not lines:
            raise RuntimeError(f"create_game failed: {proc.stdout.strip()} {proc.stderr.strip()}")
        result = json.loads(lines[-1])
        if not result.get("ok"):
            raise RuntimeError(f"create_game failed: {result.get('error')}")
        return int(result["gameID"])
