"""The bot loop: for each account, find its games, talk, plan and submit orders."""
from __future__ import annotations

import json
import logging
import random
import threading
import time
import zlib
from contextlib import nullcontext
from pathlib import Path

from .api import WebDipClient, WebDipError
from .config import BotConfig, Config
from .llm import LLMError, describe, make_llm
from .loader import LoadedGame, clean_text, load_game
from .memory import GameMemory, offer_keys
from .orders import Order
from .policy import PolicyClient, PolicyError, PolicySettings, make_planner
from .press import Negotiator, find_betrayals
from .state import all_ready
from .strategy import aim_ok, choose_aims, choose_target

log = logging.getLogger("diplobot")

PRIVATE_PRESS = ("Regular", "RulebookPress")


class DiploBot:
    def __init__(self, cfg: Config, account: BotConfig, llms: dict | None = None, only_games: set[int] | None = None,
                 policy: PolicyClient | None = None, gate: threading.Semaphore | None = None):
        self.cfg = cfg
        self.gate = gate        # shared by the bots: how many may work on a game at once (see run_bots)
        self.only_games = only_games
        self.account = account
        # the language models this bot may use, by name ("" for [llm]; see Config.llm_for); None: no model at all
        self.llms = llms
        self.client = WebDipClient(cfg.server_url, account.api_key)
        self.planner = account.resolved_planner(cfg.planner)
        self.policy = policy
        self.policy_settings = PolicySettings(samples=cfg.policy.samples, temperature=cfg.policy.temperature)
        self.log = logging.getLogger(f"diplobot.{account.name}")
        # games where our orders are saved but not ready: gameID -> (status.json URL, the humans' countries)
        self.waiting: dict[int, tuple[str, set[int]]] = {}

    # ------------------------------------------------------------------ outer loop
    def poll_once(self) -> None:
        if self.account.is_coach:
            return          # a coach only answers its player's questions (coach.py); it never plays
        try:
            games = self.client.list_games()
        except WebDipError as exc:
            self.log.error("Could not list games: %s", exc)
            return
        for g in games:
            if g.get("phase") not in ("Diplomacy", "Retreats", "Builds") or g.get("gameOver", "No") != "No":
                continue
            if g.get("status") not in ("Playing", "Left") or g.get("processStatus") != "Not-processing":
                continue
            if self.only_games and int(g["gameID"]) not in self.only_games:
                continue
            self._play_safely(int(g["gameID"]))

    def check_humans_ready(self) -> None:
        """Between polls: take our turn at once in any game where every human has marked their orders ready."""
        for game_id, (status_url, humans) in list(self.waiting.items()):
            try:
                status = self.client.fetch_file({"url": status_url})
            except Exception as exc:  # noqa: BLE001 - the next poll will look again
                self.log.debug("Game %s: could not read status: %s", game_id, exc)
                continue
            order_status = {m["countryID"]: m.get("orderStatus") for m in status.get("members", [])}
            if all_ready(humans, order_status):
                self.waiting.pop(game_id, None)
                self.log.info("Game %s: the humans are ready, so we are too", game_id)
                self._play_safely(game_id)

    def _play_safely(self, game_id: int) -> None:
        try:
            with self.gate or nullcontext():
                self.play_game(game_id)
        except LLMError as exc:
            self.log.error("Game %s: the language model could not read a message, so it was left unanswered and no "
                           "orders were submitted (will try again next poll): %s", game_id, exc)
        except PolicyError as exc:
            self.log.error("Game %s: the policy planner failed, so no orders were submitted (will try again next "
                           "poll): %s", game_id, exc)
        except WebDipError as exc:
            if exc.status == 400 and ("Invalid turn" in exc.message or "Invalid phase" in exc.message):
                self.log.info("Game %s moved on while we were thinking; will catch up next poll", game_id)
            else:
                self.log.error("Game %s: API error: %s", game_id, exc)
        except Exception:  # noqa: BLE001 - one bad game must not stop the others
            self.log.exception("Game %s: unexpected error", game_id)

    def memory_path(self, game_id: int) -> Path:
        return self.cfg.data_dir / self.account.name / f"game-{game_id}.json"

    # ------------------------------------------------------------------ one game
    def play_game(self, game_id: int) -> None:
        lg = load_game(self.client, game_id)
        s = lg.state
        # the game list is fetched once per poll, and a game can end (or be drawn) while we work through the others
        if not s.me or s.phase not in ("Diplomacy", "Retreats", "Builds"):
            self.waiting.pop(game_id, None)
            return
        path = self.memory_path(game_id)
        mem = GameMemory.load(path, game_id, s.me)
        tag = f"[{s.map.country_name(s.me)} #{game_id} {s.turn_text} {s.phase}]"
        phase_key = f"{s.turn}-{s.phase}"
        now = time.time()
        if mem.phase_key != phase_key:
            mem.phase_key = phase_key
            mem.phase_started_at = now
            mem.sent_this_phase = {}
            mem.last_submission = ""
            mem.agreements = [a for a in mem.agreements if a.expires_turn >= s.turn and not _taken(s, a)]
            self.log.info("%s new phase", tag)

        press_ok = s.press_type in PRIVATE_PRESS and not (s.press_type == "RulebookPress" and s.phase != "Diplomacy")
        # the same in every process (unlike hash() of a str), so a restart mid-phase plans what it planned before
        plan_seed = zlib.crc32(f"{game_id}-{s.me}-{phase_key}".encode())
        persona = self.account.resolved_persona()

        def plan_with(r):
            # a plan a reply describes is made the way the orders are: our own goals reviewed into r, then planned
            self._review_goals(s, mem, r, persona, tag)
            return self._plan(s, r, plan_seed)
        nego = Negotiator(self._llm_for(s), s, mem, persona=persona, rng=random.Random(plan_seed),
                          plan_seed=plan_seed, plan_with=plan_with)
        if not nego.persona.holds_grudges and mem.enemies:
            mem.enemies = []        # e.g. memory from before the persona changed: no grudges, old or new

        self._review_last_turn(lg, mem, nego, tag, press_ok)

        rel = mem.relations(s.turn, phase_key)
        plan = plan_with(rel)

        # Talk: answer what came in, then open conversations of our own
        if press_ok:
            changed = self._handle_messages(lg, mem, nego, plan, tag)
            if s.phase == "Diplomacy" and mem.openers_sent_phase != phase_key and nego.persona.takes_initiative:
                if changed:
                    rel = mem.relations(s.turn, phase_key)
                changed |= self._send_openers(mem, nego, rel, plan, tag)
                mem.openers_sent_phase = phase_key
            if changed:
                rel = mem.relations(s.turn, phase_key)
                plan = plan_with(rel)
            if mem.draw_voted and s.phase == "Diplomacy":
                self._vote_draw(s, mem, tag)

        for problem in plan.broken:
            self.log.warning("%s promise not kept: %s", tag, problem)

        # Orders
        ready = self._ready(lg, mem, press_ok, now)
        self._submit(lg, mem, plan.orders, ready, tag, plan.notes)
        if ready or not s.humans() or "status" not in lg.context.get("files", {}):
            self.waiting.pop(game_id, None)
        else:
            self.waiting[game_id] = (lg.context["files"]["status"]["url"], s.humans())
        mem.save(path)

    # ------------------------------------------------------------------ pieces
    def _llm_for(self, s):
        if self.llms is None:
            return None
        return self.llms[self.cfg.llm_for(self.account, s.me, s.map)]

    def _review_goals(self, s, mem: GameMemory, rel, persona, tag: str) -> None:
        change = review_goals(s, mem, rel, persona.holds_grudges, persona.puts_players_first)
        if change:
            self.log.info("%s %s", tag, change)
            mem.log(s.turn_text, change)

    def _plan(self, s, rel, seed: int):
        return make_planner(self.planner, s, rel, seed, self.policy, self.policy_settings).plan()

    def _review_last_turn(self, lg: LoadedGame, mem: GameMemory, nego: Negotiator, tag: str, press_ok: bool):
        """Once per adjudicated movement phase: did anyone break an agreement with us, or keep a promise?"""
        s = lg.state
        last = s.last_movement_phase()
        if not last or last["turn"] <= mem.history_checked_turn:
            return
        mem.history_checked_turn = last["turn"]
        if not nego.persona.holds_grudges:
            return                  # broken promises and attacks change nothing: no blame, no lost trust
        key = f"{last['turn']}-Diplomacy"
        for a in [a for a in mem.agreements if a.kind == "their_support" and a.phase == key]:
            kept = any(o.get("countryID") == a.country and o.get("type") == "Support move"
                       and o.get("fromTerrID") and s.map.parent(o["fromTerrID"]) == a.frm
                       and o.get("toTerrID") and s.map.parent(o["toTerrID"]) == a.to
                       for o in last.get("orders") or [])
            mem.adjust_trust(a.country, 0.1 if kept else -0.15)
            mem.log(s.turn_text, f"{s.map.country_name(a.country)} {'kept' if kept else 'broke'} a support promise")
        for country, events in find_betrayals(s, mem).items():
            name = s.map.country_name(country)
            self.log.info("%s %s betrayed us: %s", tag, name, "; ".join(events))
            mem.log(s.turn_text, f"{name} betrayed us: {'; '.join(events)}")
            mem.break_with(country)
            mem.adjust_trust(country, -0.4)
            mem.target = country
            if press_ok and not _is_bot(s, country):
                self._send(lg, mem, country, nego.compose_betrayal(country, events), tag)

    def _handle_messages(self, lg: LoadedGame, mem: GameMemory, nego: Negotiator, plan, tag: str) -> bool:
        s = lg.state
        msgs = (lg.context.get("messages") or {}).get("messages") or []
        changed = False
        for msg in sorted(msgs, key=lambda x: (x.get("timeSent", 0), x.get("id", 0))):
            mid = msg.get("id")
            if mid in mem.seen_message_ids:
                continue
            sender, to = msg.get("fromCountryID"), msg.get("toCountryID")
            text = clean_text(msg.get("message", ""))
            # not for us, or from a bot (bots don't negotiate with other bots), or empty
            if to != s.me or sender in (0, s.me, None) or sender not in s.members or _is_bot(s, sender) or not text:
                mem.mark_seen(mid)
                continue
            name = s.map.country_name(sender)
            repeat = any(c["from"] == name and c["text"] == text for c in mem.conversation(sender, 6))
            self.log.info("%s <- %s: %s", tag, name, text)
            try:
                interp = nego.interpret(sender, text)
            except LLMError:
                # keep what the earlier messages did (replies sent, promises made); this one is read again next poll
                mem.save(self.memory_path(mem.game_id))
                raise
            mem.mark_seen(mid)
            mem.add_message(sender, name, text, s.turn)
            settled = nego.settle_pending(sender, interp)
            decisions = nego.decide(sender, interp, plan)
            if settled or any(d.accepted and d.proposal.type in ("peace", "alliance", "dmz", "support_request",
                                                                  "support_offer", "order", "directive")
                                                    for d in decisions):
                changed = True
            summary = "; ".join(f"{d.proposal.type}={'yes' if d.accepted else 'no'}"
                                + (f" ({', '.join(d.orders)})" if d.orders else f" ({d.reason})" if not d.accepted else "")
                                for d in decisions if d.proposal.type not in ("other", "question", "plans"))
            self.log.info("%s    understood: %s%s%s", tag, interp.summary,
                          f" | decided: {summary}" if summary else "",
                          f" | agreed to our proposal: {', '.join(settled)}" if settled else "")
            substantive = [d for d in decisions if not d.redundant and d.proposal.type != "other"]
            if not (interp.needs_reply or substantive or settled):
                continue
            if repeat:
                self.log.info("%s    (same message as before; not answering again)", tag)
                continue
            # an obedient bot only ever answers, and whatever it was asked is already agreed above: it always
            # confirms, so a player is never left guessing whether an order was taken
            if not nego.persona.obedient and \
                    mem.sent_this_phase.get(str(sender), 0) >= self.cfg.max_replies_per_phase:
                self.log.info("%s    (reply limit reached for %s this phase)", tag, name)
                continue
            reply = nego.compose_reply(sender, text, decisions, settled)
            self._send(lg, mem, sender, reply, tag)
        return changed

    def _send_openers(self, mem: GameMemory, nego: Negotiator, rel, plan, tag: str) -> bool:
        s = nego.s
        candidates = [c for c in s.neighbours_of(s.me) if c in s.members]
        if s.turn == 0:
            candidates = [c for c in s.members if c != s.me]   # say hello to everyone in the first spring
        # only to human players, not to enemies, and not where a conversation is already going this phase
        candidates = [c for c in candidates if not _is_bot(s, c) and c not in mem.enemies
                      and s.members[c].status == "Playing" and not mem.sent_this_phase.get(str(c))]
        # in autumn only talk to those we have nothing with yet
        if s.is_fall:
            candidates = [c for c in candidates if not mem.active(s.turn, kind="peace", country=c)
                          and not mem.active(s.turn, kind="alliance", country=c)]
        # those we're at peace with first, then the rest; the target last
        candidates.sort(key=lambda c: (c == mem.target, c not in rel.peace, nego.rng.random()))
        limit = self.cfg.max_openers_per_phase + (2 if s.turn == 0 else 0)
        for c in candidates[:limit]:
            if mem.sent_this_phase.get(str(c), 0) >= self.cfg.max_replies_per_phase:
                continue
            text, proposals = nego.compose_opening(c, rel, plan)
            if not text:
                continue
            if not self._send_raw(s, mem, c, text, tag):
                continue
            mem.pending[str(c)] = {"turn": s.turn, "text": text, "proposals": [
                {"type": p.type, "territories": p.territories, "against": p.against} for p in proposals]}
            mem.note_offers(c, [k for p in proposals for k in offer_keys(p.type, p.territories, p.against)])
        return False   # proposals only become agreements once accepted, so the plan is unchanged

    def _send(self, lg: LoadedGame, mem: GameMemory, to: int, text: str, tag: str) -> None:
        self._send_raw(lg.state, mem, to, text, tag)

    def _send_raw(self, s, mem: GameMemory, to: int, text: str, tag: str) -> bool:
        if not text:
            return False
        text = s.map.abbreviate(text)       # players write "A Par - Bur", and so do we
        try:
            self.client.send_message(s.game_id, s.me, to, text)
        except WebDipError as exc:
            self.log.warning("%s could not message %s: %s", tag, s.map.country_name(to), exc)
            return False
        mem.sent_this_phase[str(to)] = mem.sent_this_phase.get(str(to), 0) + 1
        mem.add_message(to, s.map.country_name(s.me), text, s.turn)
        self.log.info("%s -> %s: %s", tag, s.map.country_name(to), text)
        return True

    def _vote_draw(self, s, mem: GameMemory, tag: str) -> None:
        try:
            self.client.set_vote(s.game_id, s.me, "Draw", True)
            self.log.info("%s voted for a draw", tag)
        except WebDipError as exc:
            self.log.warning("%s could not vote: %s", tag, exc)
        mem.draw_voted = False

    def _ready(self, lg: LoadedGame, mem: GameMemory, press_ok: bool, now: float) -> bool:
        s = lg.state
        if s.phase != "Diplomacy" or not press_ok:
            return True
        if s.humans_ready():
            return True     # nobody left to negotiate with: don't keep the people waiting
        if now - mem.phase_started_at >= self.cfg.negotiation_seconds:
            return True
        if s.process_time and s.process_time - now < 2 * self.cfg.poll_seconds + 30:
            return True
        return False

    def _submit(self, lg: LoadedGame, mem: GameMemory, orders: list[Order], ready: bool, tag: str,
                notes: list[str]) -> None:
        s = lg.state
        if not orders and s.phase != "Builds":
            if not s.order_slots:
                return
        body = [o.to_api() for o in orders]
        key = json.dumps({"o": body, "r": ready}, sort_keys=True)
        if key == mem.last_submission and self._server_has(lg, orders, ready):
            return
        returned = self.client.submit_orders(s.game_id, s.turn, s.phase, s.me, body, ready)
        mem.last_submission = key
        kept = 0
        for o in orders:
            if o.type == "Wait" or any(_same(o, r) for r in returned):
                kept += 1
            else:
                self.log.warning("%s server did not keep order: %s %s", tag, o.describe(s), o.to_api())
        desc = "; ".join(o.describe(s) for o in orders) or "(none)"
        self.log.info("%s orders%s: %s%s", tag, " READY" if ready else " (saved, still negotiating)", desc,
                      f"  [{'; '.join(notes)}]" if notes else "")
        if kept < len(orders):
            mem.last_submission = ""   # try again next poll


    @staticmethod
    def _server_has(lg: LoadedGame, orders: list[Order], ready: bool) -> bool:
        """Whether the orders and ready flag the server holds (from this poll's playercontext) are ours."""
        server = (lg.context.get("orders") or {}).get("orders") or []
        status = (lg.context.get("member") or {}).get("orderStatus") or []
        if ("Ready" in status) != ready:
            return False
        return all(o.type == "Wait" or any(_same(o, r) for r in server) for o in orders)


def _taken(s, a) -> bool:
    """A "take" directive that's done: every place in it is a centre we own, or elsewhere our unit stands."""
    if a.kind != "directive" or a.action != "take" or not a.territories:
        return False
    def held(t: int) -> bool:
        if s.map.terr[t].supply:
            return s.sc_owner.get(t) == s.me
        u = s.unit_at(t)
        return bool(u and u.country == s.me)
    return all(held(t) for t in a.territories)


def _is_bot(s, country: int) -> bool:
    member = s.members.get(country)
    return bool(member and member.is_bot)


def _same(o: Order, r: dict) -> bool:
    if r.get("type") != o.type:
        return False
    if o.type in ("Build Army", "Build Fleet", "Destroy"):
        return r.get("toTerrID") == o.to
    return (r.get("terrID") == o.terr and (o.to is None or r.get("toTerrID") == o.to)
            and (o.frm is None or r.get("fromTerrID") == o.frm))


def run(cfg: Config, once: bool = False, only_games: set[int] | None = None) -> None:
    names = cfg.llm_names_in_use()
    if cfg.llm.enabled:
        for name in names:
            settings = cfg.llm_settings(name)
            users = ([f"{c} (whichever bot plays it)" for c, n in cfg.country_llm.items() if n == name]
                     + [b.name for b in cfg.bots if b.llm == name])
            who = "the other bots" if not name else ", ".join(users)
            if make_llm(settings).available():
                log.info("Language model %s for %s", describe(settings), who)
            else:
                log.error("Language model %s (for %s) is not reachable%s; messages go unanswered (and orders "
                          "unsubmitted in games with new messages) until it is", describe(settings), who,
                          " (is `claude` installed and logged in?)" if settings.provider == "claude-code" else "")
    else:
        log.warning("No language model: fine for no-press games, but a game where a player writes to a bot stops "
                    "with an error until [llm] is enabled")
    # coaches plan too: they show their player what the planner would order
    policy_bots = [b.name for b in cfg.bots if b.resolved_planner(cfg.planner) == "policy"]
    if policy_bots:
        if not cfg.policy.url:
            raise SystemExit(f"{', '.join(policy_bots)} use the policy planner, but [policy] url is not set "
                             "(or set planner = \"heuristic\")")
        model = None
        for _ in range(cfg.policy.startup_wait_seconds):
            model = PolicyClient(cfg.policy.url, timeout=cfg.policy.timeout).health()
            if model:
                break
            time.sleep(1)
        if not model:
            raise SystemExit(f"The policy service at {cfg.policy.url} is not answering")
        log.info("Policy network %s at %s chooses orders for %s", model, cfg.policy.url, ", ".join(policy_bots))
    heuristic_bots = [b.name for b in cfg.bots if b.name not in policy_bots]
    if heuristic_bots:
        log.info("The heuristic planner chooses orders for %s", ", ".join(heuristic_bots))
    server = None
    if cfg.coaches and not once:
        from .coach import make_coaches, serve
        server = serve(make_coaches(cfg, names, bool(policy_bots)), cfg)
    # each bot its own connections to the models and the policy service, as they run on threads of their own
    bots = [DiploBot(cfg, acct, {n: make_llm(cfg.llm_settings(n)) for n in names} if cfg.llm.enabled else None,
                     only_games,
                     PolicyClient(cfg.policy.url, timeout=cfg.policy.timeout) if policy_bots else None)
            for acct in cfg.players]
    if not bots:
        if server:
            from .coach import wait
            return wait(server)     # only coaches: the page is all there is to run
        raise SystemExit("No bots configured: add [[bots]] entries with API keys to the config file")
    log.info("Running %d bot(s) against %s, %d at a time: %s", len(bots), cfg.server_url, cfg.parallel_bots,
             ", ".join(b.account.name for b in bots))
    run_bots(bots, cfg, once)


def run_bots(bots: list[DiploBot], cfg: Config, once: bool = False) -> None:
    """Every bot polls on a thread of its own, so one busy with the language model doesn't hold up the others; at
    most cfg.parallel_bots of them work on a game at once (match the model server's parallel requests, e.g.
    OLLAMA_NUM_PARALLEL: any more would only queue there)."""
    gate = threading.BoundedSemaphore(max(1, cfg.parallel_bots))
    for b in bots:
        b.gate = gate
    threads = [threading.Thread(target=_bot_loop, args=(b, cfg, once), name=b.account.name, daemon=True)
               for b in bots]
    for t in threads:
        t.start()
    for t in threads:
        while t.is_alive():
            t.join(timeout=1.0)     # in steps, so Ctrl-C still reaches the main thread


def _bot_loop(bot: DiploBot, cfg: Config, once: bool) -> None:
    while True:
        start = time.monotonic()
        try:
            bot.poll_once()
        except Exception:  # noqa: BLE001 - a bot keeps playing whatever happens
            bot.log.exception("Poll failed")
        if once:
            return
        if time.monotonic() - start >= cfg.poll_seconds:
            time.sleep(1.0)
        # until the next poll, keep an eye out for the humans readying up, so the bot can follow at once
        while (left := cfg.poll_seconds - (time.monotonic() - start)) > 0:
            time.sleep(min(left, cfg.ready_check_seconds))
            try:
                bot.check_humans_ready()
            except Exception:  # noqa: BLE001
                bot.log.exception("Checking whether the humans are ready failed")


def review_goals(s, mem: GameMemory, rel, grudges: bool, players_first: bool = False) -> str | None:
    """Our own goals: a power to expand against and the centres to go for. Reviewed each spring (the target is kept
    unless another power is clearly better), and replaced in any phase once a goal stops making sense: a centre is
    ours, a power is gone, allied or to be left alone. Players' goals come on top of these; with `players_first`
    (the persona's puts_players_first) they take clear priority: while a player's attack or take goal is active,
    the planner gets no target of ours and only our centres that don't compete with it. Our goals are kept in `mem`
    and come back when the player's goals end. Updates `mem` and `rel`; returns what changed, in words, or None."""
    before = (mem.target, list(mem.aims))
    spring = s.phase == "Diplomacy" and s.turn % 2 == 0 and mem.goals_turn < s.turn
    t = mem.target
    valid = t is not None and t in s.active_countries() and (
        (grudges and t in rel.enemies) or (t not in rel.allies and not rel.spare(t)))
    if spring or not valid:
        mem.target = choose_target(s, rel, grudges, current=t if valid else None)
    rel.target = mem.target
    mem.aims = [a for a in mem.aims if a not in mem.skip_aims and aim_ok(s, rel, a)]
    if spring or not mem.aims:
        mem.aims = choose_aims(s, rel, skip=set(mem.skip_aims))
    if spring:
        mem.goals_turn = s.turn
    rel.aims = set(mem.aims)
    if players_first and (rel.attack or rel.take):
        rel.held_target, rel.target = rel.target, None
        rel.aims = {a for a in rel.aims if s.sc_owner.get(a) is None or s.sc_owner.get(a) in rel.attack}
    if (mem.target, mem.aims) == before:
        return None
    return (f"own goals: expand against {s.map.country_name(mem.target) if mem.target else 'nobody'}; "
            f"go for {', '.join(s.map.name(a) for a in mem.aims) or 'nothing nearby'}")
