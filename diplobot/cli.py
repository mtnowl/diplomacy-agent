"""Command line: `python -m diplobot <command>`. Run with --help for the list."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import DEFAULT_PERSONAS, Config


def _toml_str(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def write_config(path: Path, cfg: Config, tester: dict | None = None) -> None:
    lines = [
        "# diplobot configuration. See README.md.",
        f"server_url = {_toml_str(cfg.server_url)}",
        f"data_dir = {_toml_str(str(cfg.data_dir))}",
        f"poll_seconds = {cfg.poll_seconds:g}",
        "# how long bots negotiate in a movement phase before marking their orders ready",
        f"negotiation_seconds = {cfg.negotiation_seconds:g}",
        f"max_replies_per_phase = {cfg.max_replies_per_phase}",
        f"max_openers_per_phase = {cfg.max_openers_per_phase}",
        "# how bots choose orders: \"policy\" (the policy network, see [policy]) or \"heuristic\"; a [[bots]] entry",
        "# can set its own. DIPLOBOT_PLANNER overrides it.",
        f"planner = {_toml_str(cfg.planner)}",
        "",
        "[llm]",
        "# Any OpenAI-compatible chat completions server. Ollama: http://localhost:11434/v1",
        f"enabled = {'true' if cfg.llm.enabled else 'false'}",
        f"base_url = {_toml_str(cfg.llm.base_url)}",
        f"model = {_toml_str(cfg.llm.model)}",
        f"api_key = {_toml_str(cfg.llm.api_key)}",
        f"temperature = {cfg.llm.temperature:g}",
        f"timeout = {cfg.llm.timeout:g}",
        "",
        "[policy]",
        "# The policy network service (compose.yml's `policy`), for bots whose planner is \"policy\".",
        "# DIPLOBOT_POLICY_URL overrides it (compose sets http://policy:8765 for the bots).",
        f"url = {_toml_str(cfg.policy.url)}",
        f"samples = {cfg.policy.samples}",
        f"temperature = {cfg.policy.temperature:g}",
        f"timeout = {cfg.policy.timeout:g}",
    ]
    for b in cfg.bots:
        lines += ["", "[[bots]]", f"name = {_toml_str(b.name)}", f"api_key = {_toml_str(b.api_key)}",
                  f"persona = {_toml_str(b.persona)}"] + ([f"voice = {_toml_str(b.voice)}"] if b.voice else []) \
            + ([f"planner = {_toml_str(b.planner)}"] if b.planner else [])
    if tester:
        lines += ["", "# A non-bot account for talking to the bots from the command line (`diplobot say`)",
                  "[tester]", f"name = {_toml_str(tester['username'])}", f"api_key = {_toml_str(tester['apiKey'])}"]
    path.write_text("\n".join(lines) + "\n")


def cmd_run(args) -> int:
    from .bot import run
    cfg = Config.load(args.config)
    if args.no_llm:
        cfg.llm.enabled = False
    run(cfg, once=args.once, only_games=set(args.game) if args.game else None)
    return 0


def cmd_setup(args) -> int:
    from .local import LocalStack
    stack = LocalStack(db_container=args.db_container, php_container=args.php_container, db_host=args.db_host)
    path = Path(args.config)
    cfg = Config.load(path) if path.exists() else Config()
    if args.server_url:
        cfg.server_url = args.server_url
    if args.model:
        cfg.llm.model = args.model
    if args.db_host:
        stack.start_processing()   # compose.yml's init service has run tools/wd_init.php already
    else:
        stack.init_site()
    # botgamecreate.php may seat any of the existing <prefix>N bot accounts, so keep them all playing
    if not args.prefix.isidentifier():
        raise SystemExit(f"Bad prefix {args.prefix!r}")
    rows = stack.sql(f"SELECT username FROM wD_Users WHERE username REGEXP '^{args.prefix}[0-9]+$' "
                     "AND FIND_IN_SET('Bot', type);")
    count = max([args.bots] + [int(r[0][len(args.prefix):]) for r in rows])
    accounts = stack.provision_bots(count, prefix=args.prefix)
    known = {b.name: b for b in cfg.bots}
    from .config import BotConfig
    cfg.bots = [known.get(a["username"]) or BotConfig(a["username"], a["apiKey"],
                                                      DEFAULT_PERSONAS[i % len(DEFAULT_PERSONAS)])
                for i, a in enumerate(accounts)]
    for b, a in zip(cfg.bots, accounts):
        b.api_key = a["apiKey"]
    tester = None
    if args.tester:
        uid = stack.ensure_user(args.tester, bot=False)
        tester = {"username": args.tester, "userID": uid, "apiKey": stack.ensure_api_key(uid, args.tester)}
    elif path.exists():
        import tomllib
        t = tomllib.loads(path.read_text()).get("tester")
        if t:
            tester = {"username": t["name"], "apiKey": t["api_key"]}
    write_config(path, cfg, tester)
    print(f"Game processing enabled. {len(accounts)} bot account(s) ready; config written to {path}:")
    for a in accounts:
        print(f"  {a['username']:<12} userID {a['userID']:<5} key {a['apiKey']}")
    if tester:
        print(f"  tester {tester['username']} key {tester['apiKey']}")
    return 0


def cmd_create_game(args) -> int:
    from .local import LocalStack
    stack = LocalStack(db_container=args.db_container, php_container=args.php_container)
    cfg = Config.load(args.config)
    names = [b.name for b in cfg.bots][: args.bots]
    users = list(args.human or [])
    if args.with_tester:
        import tomllib
        t = tomllib.loads(Path(args.config).read_text()).get("tester")
        if not t:
            raise SystemExit("No [tester] in the config; run `local setup --tester NAME` first")
        users.append(t["name"])
    ids = []
    for name in names + users:
        rows = stack.sql(f"SELECT id FROM wD_Users WHERE username = '{name}';")
        if not rows:
            raise SystemExit(f"No user {name!r}")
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
    for b in cfg.bots:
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
    import tomllib

    from .api import WebDipClient
    from .loader import clean_text, load_game
    cfg = Config.load(args.config)
    key = args.key
    if not key:
        t = tomllib.loads(Path(args.config).read_text()).get("tester")
        if not t:
            raise SystemExit("Give --key or add a [tester] to the config")
        key = t["api_key"]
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="diplobot", description="A full-press Diplomacy bot for webDiplomacy")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="play: poll the server and act for every configured bot account")
    p.add_argument("-c", "--config", default="config.toml")
    p.add_argument("--once", action="store_true", help="one pass over all games, then exit")
    p.add_argument("--no-llm", action="store_true", help="don't use a language model (template messages)")
    p.add_argument("--game", type=int, action="append", help="only play this game ID (repeatable)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("check", help="submit every generated order in a game to check the server accepts them")
    p.add_argument("-c", "--config", default="config.toml")
    p.add_argument("--game", type=int, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("say", help="send a message to a country as the tester account")
    p.add_argument("-c", "--config", default="config.toml")
    p.add_argument("--game", type=int, required=True)
    p.add_argument("--to", required=True, help="country name, e.g. France")
    p.add_argument("--key", help="API key to send as (default: the [tester] in the config)")
    p.add_argument("--wait", type=float, default=0, help="seconds to wait for a reply")
    p.add_argument("message")
    p.set_defaults(func=cmd_say)

    local = sub.add_parser("local", help="helpers for a local webDiplomacy docker stack")
    lsub = local.add_subparsers(dest="lcmd", required=True)
    for name, func, help_ in (("setup", cmd_setup, "create bot accounts + API keys and write the config"),
                              ("create-game", cmd_create_game, "create and start a game with the bots"),
                              ("make-admin", cmd_admin, "make a registered user an admin"),
                              ("player", cmd_player, "create an account to log on to the site with (an admin)"),
                              ("unpause", cmd_unpause, "let the gamemaster process games again")):
        lp = lsub.add_parser(name, help=help_)
        lp.add_argument("--db-container", default="webdiplomacy-db")
        lp.add_argument("--php-container", default="webdiplomacy-php-fpm-1")
        lp.set_defaults(func=func)
        if name == "setup":
            lp.add_argument("-c", "--config", default="config.toml")
            lp.add_argument("--bots", type=int, default=6, help="number of bot accounts (6 fills a game with you)")
            lp.add_argument("--prefix", default="dipgpt",
                            help="username prefix; botgamecreate.php picks full-press bots named dipgpt*")
            lp.add_argument("--server-url")
            lp.add_argument("--db-host", help="reach the database at this host with a mysql client, not docker exec")
            lp.add_argument("--model", help="language model for the bots (written to [llm] model)")
            lp.add_argument("--tester", help="also create a non-bot account with this name, for `diplobot say`")
        elif name == "create-game":
            lp.add_argument("-c", "--config", default="config.toml")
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
