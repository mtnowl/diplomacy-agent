"""The coach: a bot with persona = "coach", run on a player's own account, that answers the player's questions.

It is the same bot as the others, seen from the player's side of the board. Because it signs in with the player's
API key, the loader gives it exactly what the player sees: the board, the turn history, the player's private
messages (and the public ones) and the orders the player has saved but not yet readied. On top of that it uses the
bots' own planning: the planner (the policy network, normally) chooses orders for the player's units, steered by
the goals a bot would pick for itself in that position, and plays each other power in turn to guess their orders.
All of that goes to the language model, with the question and the conversation so far, and it answers as a coach.

A coach never plays: it submits no orders, sends no messages and casts no votes (DiploBot.poll_once skips it,
and `check` and `create-game` leave it out). The player talks to it on a small web page (coach.html) that `run`
serves beside the bots, or `diplobot coach` on its own, at http://localhost:43100 by default. The conversations are
kept in the coach's memory file for each game, like a bot's conversations with players.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import zlib
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .api import WebDipError
from .bot import DiploBot
from .config import BotConfig, Config
from .llm import LLMError, describe, make_llm
from .loader import LoadedGame, clean_text, load_game
from .memory import GameMemory
from .orders import Order
from .policy import PolicyClient, PolicyError
from .press import board_brief, turn_label
from .strategy import Relations

log = logging.getLogger("diplobot.coach")

PAGE = Path(__file__).with_name("coach.html")
ALL_TURNS = 1000            # messageTurns: every turn's messages, not just this one's
CONVERSATION_TURNS = 12     # earlier questions and answers the model sees
MESSAGES_SHOWN = 80         # the most recent game messages the model sees
YOU, COACH = "You", "Coach"


@dataclass
class View:
    """What the coach sees of one game: what the player sees, and what the planner makes of it."""
    lg: LoadedGame
    mem: GameMemory
    status: str = ""                                    # the player's order status, in words
    saved: list[Order] = field(default_factory=list)    # the player's orders as the server holds them (type "": none)
    suggested: list[Order] = field(default_factory=list)    # the planner's orders for the player's units
    rel: Relations | None = None                        # the goals a bot would pick in the player's place
    predicted: dict[str, list[Order]] = field(default_factory=dict)     # country -> the planner's guess
    last_turn: dict[str, list[tuple[Order, str]]] = field(default_factory=dict)  # country -> (order, result)
    last_turn_text: str = ""
    messages: list[str] = field(default_factory=list)   # private and public, oldest first
    ready: list[str] = field(default_factory=list)      # powers that have marked their orders ready

    @property
    def s(self):
        return self.lg.state

    def orders(self, short: bool) -> dict:
        """The orders in words: `short` as players write them ("F Edi -> NWG", for the page), otherwise with full
        names (for the model, which reads those best, as with the bots)."""
        s = self.s
        say = lambda os_: [_say(s, o, short) for o in os_]     # noqa: E731
        return {"saved": say(self.saved), "suggested": say(self.suggested),
                "goals": _goals(s, self.rel, short) if self.rel else "",
                "predicted": {c: say(os_) for c, os_ in self.predicted.items()},
                "lastTurn": {c: [_say(s, o, short) + r for o, r in os_] for c, os_ in self.last_turn.items()}}


class Coach:
    def __init__(self, cfg: Config, account: BotConfig, llm, policy: PolicyClient | None):
        # the bot machinery on the player's account: loading, memory, goals and planner (DiploBot never plays a
        # coach's games: poll_once returns at once for one)
        self.bot = DiploBot(cfg, account, None, policy=policy)
        self.llm = llm      # [coach_llm]; None when [llm] is disabled
        self.cfg = cfg
        self.account = account
        self.persona = account.resolved_persona()
        self.lock = threading.Lock()     # one question at a time per coach: each reads and writes the memory file

    @property
    def name(self) -> str:
        return self.account.name

    # ------------------------------------------------------------------ games
    def games(self) -> list[dict]:
        out = []
        for g in self.bot.client.list_games():
            out.append({"coach": self.name, "gameID": int(g["gameID"]), "name": g.get("name", ""),
                        "countryID": g.get("countryID"), "turn": g.get("turn"), "phase": g.get("phase"),
                        "turnText": turn_label(g.get("turn"), g.get("phase")) if g.get("phase") != "Pre-game" else "Pre-game",
                        "over": g.get("gameOver", "No") != "No"})
        return sorted(out, key=lambda g: (g["over"], -g["gameID"]))

    # ------------------------------------------------------------------ looking
    def look(self, game_id: int) -> View:
        """Load the game as the player sees it, and plan it the way a bot in their place would."""
        lg = load_game(self.bot.client, game_id, message_turns=ALL_TURNS)
        s = lg.state
        if not s.me:
            raise CoachError(f"{self.name} has no country in game {game_id}")
        mem = GameMemory.load(self.bot.memory_path(game_id), game_id, s.me)
        v = View(lg=lg, mem=mem)
        v.status, v.saved = _saved_orders(lg)
        v.last_turn_text, v.last_turn = _last_turn(s)
        v.messages = _messages(lg)
        m = s.map
        v.ready = sorted(m.country_name(c) for c, st in s.order_status.items()
                         if c != s.me and st and "Ready" in st)
        if s.phase in ("Diplomacy", "Retreats", "Builds") and s.game_over == "No":
            phase_key = f"{s.turn}-{s.phase}"
            seed = zlib.crc32(f"{game_id}-{s.me}-{phase_key}".encode())
            rel = mem.relations(s.turn, phase_key)
            # the goals a bot would set itself here (a power to expand against, centres to go for), kept in the
            # coach's memory so they only change when a bot's would
            self.bot._review_goals(s, mem, rel, self.persona, f"[coach {self.name} #{game_id}]")
            v.rel = rel
            v.suggested = self.bot._plan(s, rel, seed).orders
            if s.phase == "Diplomacy":
                for c in sorted(s.active_countries(), key=m.country_name):
                    if c == s.me or not s.units_of(c):
                        continue
                    theirs = replace(s, me=c, order_slots=[])     # the board from their side, with no deals
                    v.predicted[m.country_name(c)] = self.bot._plan(theirs, Relations(), seed).orders
        return v

    def view_json(self, v: View) -> dict:
        s, m = v.s, v.s.map
        return {
            "coach": self.name, "gameID": s.game_id, "name": v.lg.context.get("game", {}).get("name", ""),
            "country": m.country_name(s.me), "turnText": turn_label(s.turn, s.phase), "phase": s.phase,
            "deadline": s.process_time, "status": v.status, **v.orders(short=True),
            "lastTurnText": v.last_turn_text,
            "ready": v.ready, "messages": len(v.messages),
            "centres": {m.country_name(c): s.sc_count(c) for c in sorted(s.members, key=lambda c: -s.sc_count(c))},
            "conversation": [{"from": c["from"], "text": c["text"], "turn": turn_label(c.get("turn"))}
                             for c in v.mem.conversation(s.me, 30)],
            "server": self.cfg.server_url,
        }

    # ------------------------------------------------------------------ talking
    def ask(self, game_id: int, question: str) -> dict:
        question = question.strip()
        if not question:
            raise CoachError("Ask a question")
        with self.lock:
            v = self.look(game_id)
            s = v.s
            if self.llm is None:
                raise CoachError("The coach needs a language model, and [llm] is disabled")
            answer = self.llm.chat([{"role": "system", "content": self._system_prompt(s)},
                               {"role": "user", "content": self._prompt(v, question)}],
                              temperature=0.5, max_tokens=900).strip()
            if not answer:
                raise LLMError("the model gave an empty answer")
            answer = s.map.abbreviate(answer)       # as the bots write to players: "A Par - Bur"
            v.mem.add_message(s.me, YOU, question, s.turn)
            v.mem.add_message(s.me, COACH, answer, s.turn)
            v.mem.save(self.bot.memory_path(game_id))
            return {"answer": answer, "view": self.view_json(v)}

    def forget(self, game_id: int) -> dict:
        with self.lock:
            v = self.look(game_id)
            v.mem.conversations.pop(str(v.s.me), None)
            v.mem.save(self.bot.memory_path(game_id))
            return self.view_json(v)

    def _system_prompt(self, s) -> str:
        country = s.map.country_name(s.me)
        return (
            f"You are {self.persona.voice}. You are coaching the person who plays {country} in a game of Diplomacy "
            f"on webDiplomacy, privately: nobody else sees this conversation. In the briefing, \"you\" and \"your\" "
            f"mean {country}, the player you coach.\n"
            f"You see what they see: the board, last turn's results, their private messages and the public ones, "
            f"and the orders they have saved so far. You also have two aids they don't: the orders a policy network "
            f"trained on strong human games would give their units, and the orders it expects each other power to "
            f"give. The network plays without press: it knows nothing of the deals in the messages, so treat its "
            f"orders as a strong instinct to check against the diplomacy, not as the answer, and its predictions as "
            f"likely moves, not knowledge.\n"
            f"Answer their question directly and concretely. Write territories as the standard abbreviations "
            f"Diplomacy players use (Par, Bur, Mun, StP, MAO, ENG, NTH, NWG) and orders in standard notation "
            f"(A Par - Bur, F NTH S A Yor - Bel, A Mun H), and give the reasons: who can reach what, which moves bounce, which "
            f"supports can be cut, which centres are left open in autumn. When they ask about their orders, check "
            f"the saved ones for mistakes (a unit left without a useful order, an attack that only bounces, a "
            f"support that can't reach). Weigh the diplomacy: what each power has told them, whether the board "
            f"backs it up, who may be lying, and what they could say to whom. If they ask you to write a message, "
            f"write it for them to send. You can't act in the game yourself: never say you have ordered or sent "
            f"anything. Be honest when it's a judgement call. Keep it short (a few short paragraphs or a list) "
            f"unless they ask for more. Plain text: \"- \" for lists is fine, no headings, tables or bold.")

    def _prompt(self, v: View, question: str) -> str:
        s, m = v.s, v.s.map
        parts = [board_brief(s, everyone=True)]
        if s.process_time:
            mins = int((s.process_time - time.time()) // 60)
            parts.append(f"This phase ends in about {mins} minutes." if mins >= 0 else "This phase is due now.")
        bots = sorted(m.country_name(c) for c, mb in s.members.items() if mb.is_bot and c != s.me)
        if bots:
            parts.append(f"Played by bots (which read and answer messages): {', '.join(bots)}.")
        if v.ready:
            parts.append(f"Already marked ready: {', '.join(v.ready)}. Ready doesn't lock anything: a power can "
                         f"change its orders until the phase ends, and the bots keep reading messages and change "
                         f"their orders for deals they accept, so talking still matters this phase.")
        full = v.orders(short=False)
        if full["lastTurn"]:
            parts.append(f"Last turn ({v.last_turn_text}), every power's orders and what happened:\n"
                         + "\n".join(f"- {c}: {'; '.join(os_)}" for c, os_ in full["lastTurn"].items()))
        if v.messages:
            shown = v.messages[-MESSAGES_SHOWN:]
            more = f" (the last {len(shown)} of {len(v.messages)})" if len(shown) < len(v.messages) else ""
            parts.append(f"Messages{more}, oldest first, each marked with the turn it was sent; it is now "
                         f"{s.turn_text}:\n" + "\n".join(shown))
        else:
            parts.append("No messages have been sent to or by them.")
        parts.append(f"Their orders: {v.status}"
                     + (":\n" + "\n".join(f"- {o}" for o in full["saved"]) if full["saved"] else "."))
        if full["suggested"]:
            parts.append("The policy network's orders for their units (steered towards: "
                         f"{full['goals'] or 'nothing in particular'}):\n"
                         + "\n".join(f"- {o}" for o in full["suggested"]))
        if full["predicted"]:
            parts.append("What the network expects the other powers to order this turn:\n"
                         + "\n".join(f"- {c}: {'; '.join(os_)}" for c, os_ in full["predicted"].items()))
        # abbreviations spelt out for the model, as the bots read players' messages
        convo = [f"{c['from']}: {m.expand_abbreviations(c['text'])}"
                 for c in v.mem.conversation(s.me, CONVERSATION_TURNS)]
        if convo:
            parts.append("Your conversation with them so far (a message you drafted here has only been sent if it "
                         "is under Messages above):\n" + "\n\n".join(convo))
        parts.append(f"They ask: {m.expand_abbreviations(question)}")
        return "\n\n".join(parts)


class CoachError(Exception):
    pass


# ---------------------------------------------------------------------- what the player sees, in words
def _saved_orders(lg: LoadedGame) -> tuple[str, list[Order]]:
    s = lg.state
    status = (lg.context.get("member") or {}).get("orderStatus") or []
    if not s.order_slots:
        return "nothing to order this phase", []
    if "Ready" in status:
        words = "saved and marked ready"
    elif "Completed" in status:
        words = "saved for every unit, not yet marked ready"
    elif "Saved" in status:
        words = "some saved, not yet marked ready"
    else:
        words = "none saved yet (what the server holds are the defaults)"
    out = []
    for o in s.order_slots:
        t = o.get("type")
        needs_to = t in ("Move", "Support hold", "Support move", "Convoy", "Retreat", "Build Army", "Build Fleet",
                         "Destroy")
        if not t or (needs_to and not o.get("toTerrID")) or (t in ("Support move", "Convoy") and not o.get("fromTerrID")):
            out.append(Order("", terr=o.get("terrID"), unit_type=o.get("unitType")))   # not chosen yet
        else:
            out.append(_order(o))
    return words, out


def _say(s, o: Order, short: bool) -> str:
    if not o.type:
        unit = "A" if o.unit_type == "Army" else "F"
        where = (s.map.abbreviation if short else s.map.name)(o.terr) if o.terr else None
        return f"{unit} {where}: no order yet" if where else "not chosen yet"
    return o.describe(s, short)


def _order(o: dict) -> Order:
    """An order from the API or history.json (which say viaConvoy as "Yes"/"No" or true/false)."""
    via = o.get("viaConvoy")
    return Order(o.get("type") or "Hold", terr=o.get("terrID"), to=o.get("toTerrID"), frm=o.get("fromTerrID"),
                 via_convoy=via is True or via == "Yes", unit_type=o.get("unitType"))


def _last_turn(s) -> tuple[str, dict[str, list[tuple[Order, str]]]]:
    last = s.last_movement_phase()
    if not last:
        return "", {}
    out: dict[str, list[tuple[Order, str]]] = {}
    for o in last.get("orders") or []:
        result = ""
        t, ok = o.get("type"), o.get("success")
        if t == "Move":
            result += " (succeeded)" if ok else " (failed)"
        elif t in ("Support hold", "Support move", "Convoy") and not ok:
            result += " (failed)"
        if o.get("dislodged"):
            result += " (dislodged)"
        out.setdefault(s.map.country_name(o.get("countryID")), []).append((_order(o), result))
    return last.get("turnText") or turn_label(last.get("turn")), dict(sorted(out.items()))


def _messages(lg: LoadedGame) -> list[str]:
    s, m = lg.state, lg.state.map
    private = (lg.context.get("messages") or {}).get("messages") or []
    public = [x for x in (lg.messages_json or {}).get("messages") or [] if not x.get("toCountryID")]
    out = []
    for x in sorted(private + public, key=lambda x: (x.get("timeSent", 0), x.get("id", 0))):
        text = clean_text(x.get("message", ""))
        if not text:
            continue
        sender = m.country_name(x["fromCountryID"]) if x.get("fromCountryID") else "Game"
        to = m.country_name(x["toCountryID"]) if x.get("toCountryID") else "everyone"
        out.append(f"[{turn_label(x.get('turn'))}] {sender} to {to}: {text}")
    return out


def _goals(s, rel: Relations, short: bool) -> str:
    m = s.map
    name = m.abbreviation if short else m.name
    bits = []
    if rel.target is not None:
        bits.append(f"expanding against {m.country_name(rel.target)}")
    if rel.aims:
        bits.append("taking " + ", ".join(sorted(name(t) for t in rel.aims)))
    return "; ".join(bits)


# ---------------------------------------------------------------------- the web page
def make_coaches(cfg: Config, policy: bool) -> list[Coach]:
    if cfg.llm.enabled:
        if make_llm(cfg.coach_llm).available():
            log.info("Language model %s for the coach", describe(cfg.coach_llm))
        else:
            log.error("Language model %s (for the coach, [coach_llm]) is not reachable; questions fail until it is",
                      describe(cfg.coach_llm))
    return [Coach(cfg, acct, make_llm(cfg.coach_llm) if cfg.llm.enabled else None,
                  PolicyClient(cfg.policy.url, timeout=cfg.policy.timeout) if policy else None)
            for acct in cfg.coaches]


def serve(coaches: list[Coach], cfg: Config) -> ThreadingHTTPServer:
    """Serve the coaches' page on a thread of its own; returns the server."""
    by_name = {c.name: c for c in coaches}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):     # noqa: N802 - quiet; errors are logged below
            log.debug("%s %s", self.address_string(), fmt % args)

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data) -> None:
            self._send(code, json.dumps(data).encode(), "application/json")

        def _coach(self, q: dict) -> tuple[Coach, int]:
            name = q.get("coach") or (next(iter(by_name)) if len(by_name) == 1 else "")
            if name not in by_name:
                raise CoachError(f"No coach {name!r}")
            return by_name[name], int(q["game"])

        def _answer(self, fn) -> None:
            try:
                self._json(200, fn())
            except (CoachError, KeyError, ValueError) as exc:
                self._json(400, {"error": str(exc)})
            except LLMError as exc:
                log.error("Coach: the language model failed: %s", exc)
                self._json(502, {"error": f"The language model failed: {exc}"})
            except PolicyError as exc:
                log.error("Coach: the planner failed: %s", exc)
                self._json(502, {"error": f"The planner failed: {exc}"})
            except WebDipError as exc:
                log.error("Coach: webDiplomacy: %s", exc)
                self._json(502, {"error": f"webDiplomacy: {exc}"})
            except Exception as exc:  # noqa: BLE001 - the page shows it; the server keeps going
                log.exception("Coach: unexpected error")
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_GET(self):  # noqa: N802
            url = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}
            if url.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/games":
                self._answer(lambda: {"games": [g for c in coaches for g in c.games()]})
            elif url.path == "/api/game":
                self._answer(lambda: (lambda c, g: c.view_json(c.look(g)))(*self._coach(q)))
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            url = urlparse(self.path)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                return self._json(400, {"error": "bad JSON"})
            if url.path == "/api/ask":
                self._answer(lambda: (lambda c, g: c.ask(g, str(body.get("question", ""))))(*self._coach(body)))
            elif url.path == "/api/forget":
                self._answer(lambda: (lambda c, g: c.forget(g))(*self._coach(body)))
            else:
                self._json(404, {"error": "not found"})

    server = ThreadingHTTPServer((cfg.coach_host, cfg.coach_port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="coach", daemon=True).start()
    shown = "localhost" if cfg.coach_host in ("0.0.0.0", "127.0.0.1", "::") else cfg.coach_host
    log.info("Coach for %s: http://%s:%d", ", ".join(by_name), shown, cfg.coach_port)
    return server


def wait(server: ThreadingHTTPServer) -> None:
    try:
        while True:
            time.sleep(1.0)     # in steps, so Ctrl-C still reaches the main thread
    except KeyboardInterrupt:
        server.shutdown()


def run_coaches(cfg: Config) -> None:
    """`diplobot coach`: the page alone, with no bots playing."""
    policy = any(b.resolved_planner(cfg.planner) == "policy" for b in cfg.coaches)
    if policy and not PolicyClient(cfg.policy.url, timeout=cfg.policy.timeout).health():
        raise SystemExit(f"The policy service at {cfg.policy.url} is not answering (the coach uses it to suggest "
                         "orders; or give the coach planner = \"heuristic\")")
    wait(serve(make_coaches(cfg, policy), cfg))
