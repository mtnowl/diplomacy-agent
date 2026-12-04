"""Command line: `python -m diplobot <command>`. Run with --help for the list."""
from __future__ import annotations

import argparse
import logging
import sys

from .config import Config, TesterConfig, write_keys

CONFIG_HELP = ("settings file; repeat to layer them, later ones winning (default: diplobot.toml, then "
               "diplobot.local.toml if it exists). API keys come from keys.toml")


def cmd_run(args) -> int:
    from .bot import run
    cfg = Config.load(args.config)
    missing = cfg.missing_keys()
    if missing:
        raise SystemExit(f"No API key for {', '.join(missing)} in {cfg.keys_file}: run `diplobot local setup` "
                         "(local docker stack), or add them under [keys] (name = \"key\")")
    if args.no_llm:
        cfg.llm.enabled = False
    run(cfg, once=args.once, only_games=set(args.game) if args.game else None)
    return 0


def cmd_setup(args) -> int:
    """Make sure every configured bot (and the tester) has an account and an API key; write the keys file."""
    from .local import LocalStack
    stack = LocalStack(db_container=args.db_container, php_container=args.php_container, db_host=args.db_host)
    cfg = Config.load(args.config)
    if not cfg.bots:
        raise SystemExit("No [[bots]] in the config")
    if args.db_host:
        stack.start_processing()   # compose.yml's init service has run tools/wd_init.php already
    else:
        stack.init_site()
    keys = {}
    for b in cfg.bots:
        # a coach runs on a player's own account (usually created already, by compose's init or `local player`)
        uid = stack.ensure_user(b.name, bot=not b.is_coach)
        keys[b.name] = stack.ensure_api_key(uid, b.name)
    tester = None
    name = args.tester or cfg.tester.name
    if name:
        uid = stack.ensure_user(name, bot=False)
        tester = TesterConfig(name, stack.ensure_api_key(uid, name))
    write_keys(cfg.keys_file, keys, tester)
    print(f"Game processing enabled. {len(keys)} bot account(s) ready; API keys in {cfg.keys_file}: "
          + ", ".join(keys) + (f"; tester {tester.name}" if tester else ""))
    if any(n.startswith("dipgpt") for n in keys):
        # botgamecreate.php seats any dipgpt* bot account in a full-press game: each needs a bot playing it
        rows = stack.sql("SELECT username FROM wD_Users WHERE username LIKE 'dipgpt%' AND FIND_IN_SET('Bot', type);")
        unplayed = sorted({r[0] for r in rows} - set(keys))
        if unplayed:
            print(f"Warning: {', '.join(unplayed)} can be seated by botgamecreate.php but no [[bots]] entry plays "
                  "them; add them to diplobot.toml")
    return 0


def cmd_create_game(args) -> int:
    from .local import LocalStack
    stack = LocalStack(db_container=args.db_container, php_container=args.php_container)
    cfg = Config.load(args.config)
    names = [b.name for b in cfg.players][: args.bots]
    users = list(args.human or [])
    if args.with_tester:
        if not cfg.tester.name:
            raise SystemExit("No [tester] in the config; set [tester] name, or run `local setup --tester NAME`")
        users.append(cfg.tester.name)
    ids = []
    for name in names + users:
        rows = stack.sql(f"SELECT id FROM wD_Users WHERE username = '{name}';")
        if not rows:
            raise SystemExit(f"No user {name!r} (run `diplobot local setup` with this config first)")
        ids.append(int(rows[0][0]))
    if len(ids) != 7:
        print(f"Warning: Classic needs 7 players and {len(ids)} were given; the game will wait for more to join.")
    stack.start_processing()
    gid = stack.create_game(args.name, ids, phase_minutes=args.phase_minutes, press=args.press)
    print(f"Created game {gid} ({args.name}) with {', '.join(names + users)}")
    print(f"  {cfg.server_url}/board.php?gameID={gid}")
    return 0


def cmd_admin(args) -> int:
    from .local import LocalStack
    LocalStack(db_container=args.db_container).make_admin(args.username)
    print(f"{args.username} is now an admin")
    return 0


def cmd_player(args) -> int:
    from .local import LocalStack
    stack = LocalStack(db_container=args.db_container, php_container=args.php_container)
    stack.init_site(player=(args.username, args.password))
    print(f"Account {args.username} ready to log on with password {args.password!r}; it is an admin")
    return 0


def cmd_unpause(args) -> int:
    from .local import LocalStack
    LocalStack(db_container=args.db_container).start_processing()
    print("Game processing re-enabled")
    return 0


def cmd_check(args) -> int:
    from .api import WebDipClient
    from .validate import validate_game
    cfg = Config.load(args.config)
    total = failed = 0
    for b in cfg.players:       # never a coach: this overwrites the account's saved orders
        client = WebDipClient(cfg.server_url, b.api_key)
        try:
            t, f = validate_game(client, args.game, limit=args.limit)
        except Exception as exc:  # noqa: BLE001
            print(f"{b.name}: skipped ({exc})")
            continue
        total += t
        failed += f
    print(f"{total - failed}/{total} generated orders accepted by the server")
    return 1 if failed else 0


def cmd_say(args) -> int:
    """Send a message as the tester account (or any API key) and optionally wait for replies."""
    import time

    from .api import WebDipClient
    from .loader import clean_text, load_game
    cfg = Config.load(args.config)
    key = args.key or cfg.tester.api_key
    if not key:
        raise SystemExit("Give --key, or set up a tester: `diplobot local setup --tester NAME`")
    client = WebDipClient(cfg.server_url, key)
    lg = load_game(client, args.game)
    s = lg.state
    to = s.map.country_id(args.to)
    if to is None:
        raise SystemExit(f"Unknown country {args.to!r}")
    client.send_message(s.game_id, s.me, to, args.message)
    print(f"{s.map.country_name(s.me)} -> {s.map.country_name(to)}: {args.message}")
    if args.wait:
        since = int(time.time()) - 5
        deadline = time.time() + args.wait
        seen = set()
        while time.time() < deadline:
            ctx = client.player_context(args.game, orders=False, messages=True, messages_since=since)
            for m in (ctx.get("messages") or {}).get("messages") or []:
                if m["id"] in seen or m["fromCountryID"] != to or m["toCountryID"] != s.me:
                    continue
                seen.add(m["id"])
                print(f"{s.map.country_name(to)} -> {s.map.country_name(s.me)}: {clean_text(m['message'])}")
            if seen:
                break
            time.sleep(3)
        if not seen:
            print("(no reply yet)")
    return 0


def cmd_coach(args) -> int:
    from .coach import run_coaches
    cfg = Config.load(args.config)
    if args.port:
        cfg.coach_port = args.port
    if not cfg.coaches:
        raise SystemExit("No coach configured: add a [[bots]] entry with your account's name and persona = \"coach\"")
    missing = [b.name for b in cfg.coaches if not b.api_key]
    if missing:
        raise SystemExit(f"No API key for {', '.join(missing)} in {cfg.keys_file}: run `diplobot local setup`")
    run_coaches(cfg)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="diplobot", description="A full-press Diplomacy bot for webDiplomacy")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="play: poll the server and act for every configured bot account")
    p.add_argument("-c", "--config", action="append", help=CONFIG_HELP)
    p.add_argument("--once", action="store_true", help="one pass over all games, then exit")
    p.add_argument("--no-llm", action="store_true",
                   help="no language model: for no-press games (bots can't read messages)")
    p.add_argument("--game", type=int, action="append", help="only play this game ID (repeatable)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("coach", help="only the coaches' web page (`run` serves it too, beside the bots)")
    p.add_argument("-c", "--config", action="append", help=CONFIG_HELP)
    p.add_argument("--port", type=int, help="port for the page (default: coach_port, 43100)")
    p.set_defaults(func=cmd_coach)

    p = sub.add_parser("check", help="submit every generated order in a game to check the server accepts them")
    p.add_argument("-c", "--config", action="append", help=CONFIG_HELP)
    p.add_argument("--game", type=int, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("say", help="send a message to a country as the tester account")
    p.add_argument("-c", "--config", action="append", help=CONFIG_HELP)
    p.add_argument("--game", type=int, required=True)
    p.add_argument("--to", required=True, help="country name, e.g. France")
    p.add_argument("--key", help="API key to send as (default: the [tester] in the config)")
    p.add_argument("--wait", type=float, default=0, help="seconds to wait for a reply")
    p.add_argument("message")
    p.set_defaults(func=cmd_say)

    local = sub.add_parser("local", help="helpers for a local webDiplomacy docker stack")
    lsub = local.add_subparsers(dest="lcmd", required=True)
    for name, func, help_ in (("setup", cmd_setup, "create the configured bots' accounts + API keys, write keys.toml"),
                              ("create-game", cmd_create_game, "create and start a game with the bots"),
                              ("make-admin", cmd_admin, "make a registered user an admin"),
                              ("player", cmd_player, "create an account to log on to the site with (an admin)"),
                              ("unpause", cmd_unpause, "let the gamemaster process games again")):
        lp = lsub.add_parser(name, help=help_)
        lp.add_argument("--db-container", default="webdiplomacy-db")
        lp.add_argument("--php-container", default="webdiplomacy-php-fpm-1")
        lp.set_defaults(func=func)
        if name == "setup":
            lp.add_argument("-c", "--config", action="append", help=CONFIG_HELP)
            lp.add_argument("--db-host", help="reach the database at this host with a mysql client, not docker exec")
            lp.add_argument("--tester", help="also create a non-bot account with this name, for `diplobot say` "
                                             "(default: the config's [tester] name, if any)")
        elif name == "create-game":
            lp.add_argument("-c", "--config", action="append", help=CONFIG_HELP)
            lp.add_argument("--name", default="diplobot game")
            lp.add_argument("--bots", type=int, default=7, help="how many configured bots to seat")
            lp.add_argument("--human", action="append", help="a registered username to seat as well")
            lp.add_argument("--with-tester", action="store_true", help="seat the [tester] account too")
            lp.add_argument("--phase-minutes", type=int, default=24 * 60)
            lp.add_argument("--press", default="Regular", choices=["Regular", "PublicPressOnly", "NoPress",
                                                                    "RulebookPress"])
        elif name == "make-admin":
            lp.add_argument("username")
        elif name == "player":
            lp.add_argument("username")
            lp.add_argument("--password", required=True)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if not args.verbose:
        logging.getLogger("urllib3").setLevel(logging.WARNING)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
