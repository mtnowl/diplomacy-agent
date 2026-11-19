"""Press: reading, deciding on and writing natural-language messages.

The language model does the language: it turns a player's message into structured proposals, and turns the bot's
decisions into an in-character reply. The game engine does the deciding: whether a requested support is legal and
sensible, whether a demilitarised zone fits our plans, whether a power can be trusted. That split keeps a small
local model from talking the bot into illegal or self-destructive orders, and the bot still works (with plainer
wording) when no model is reachable.

What the engine agrees to depends on the bot's persona (personas.py): the standard one weighs each proposal on its
merits, the obedient one goes along with anything that is physically possible.
"""
from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass, field

from .llm import LLM, LLMError
from .memory import Agreement, GameMemory
from .orders import Order, unit_options
from .personas import Persona, resolve
from .state import GameState
from .strategy import Plan, Relations

log = logging.getLogger(__name__)

PROPOSAL_TYPES = ("peace", "alliance", "dmz", "support_request", "support_offer", "move_request", "draw",
                  "question", "threat", "other")


@dataclass
class Proposal:
    type: str
    territories: list[int] = field(default_factory=list)
    frm: int | None = None
    to: int | None = None
    against: int | None = None
    text: str = ""


@dataclass
class Interpretation:
    summary: str
    proposals: list[Proposal]
    needs_reply: bool = True
    answer_to_ours: str = "none"    # 'accept', 'partial', 'reject' or 'none': their answer to our last proposal
    accepted_kinds: list[str] = field(default_factory=list)   # for 'partial': which kinds they agreed to


@dataclass
class Decision:
    proposal: Proposal
    accepted: bool
    reason: str
    redundant: bool = False     # it was already agreed: nothing new to answer


# ---------------------------------------------------------------------- briefing text
def board_brief(state: GameState, focus: int | None = None) -> str:
    m = state.map
    lines = [f"It is {state.turn_text} ({state.phase} phase). You are {m.country_name(state.me)}. "
             f"{m.sc_target} supply centres win."]
    standings = sorted(((state.sc_count(c), m.country_name(c)) for c in state.members), reverse=True)
    lines.append("Supply centres: " + ", ".join(f"{name} {n}" for n, name in standings) + ".")
    for c in [state.me] + ([focus] if focus and focus != state.me else []):
        units = ", ".join(state.unit_label(u) for u in state.units_of(c)) or "none"
        scs = ", ".join(sorted(m.name(t) for t, o in state.sc_owner.items() if o == c)) or "none"
        who = "Your" if c == state.me else f"{m.country_name(c)}'s"
        lines.append(f"{who} units: {units}. {who} centres: {scs}.")
    return "\n".join(lines)


def relations_brief(state: GameState, memory: GameMemory, focus: int | None = None) -> str:
    m = state.map
    out = []
    for a in memory.active(state.turn):
        if focus is not None and a.country != focus:
            continue
        who = m.country_name(a.country)
        if a.kind == "peace":
            out.append(f"peace with {who} (until {1901 + a.expires_turn // 2})")
        elif a.kind == "alliance":
            out.append(f"alliance with {who}" + (f" against {m.country_name(a.against)}" if a.against else ""))
        elif a.kind == "dmz":
            out.append(f"demilitarised zone with {who}: {', '.join(m.name(t) for t in a.territories)}")
        elif a.kind == "support":
            what = f"{m.name(a.frm)} -> {m.name(a.to)}" if a.to else f"{m.name(a.frm)} holding"
            out.append(f"you promised {who} to support {what} this turn")
        elif a.kind == "their_support":
            out.append(f"{who} promised to support your {m.name(a.frm)} -> {m.name(a.to)}")
    for c in memory.enemies:
        if focus is None or c == focus:
            out.append(f"{m.country_name(c)} has attacked you and is not to be trusted")
    return "; ".join(out) if out else "no agreements yet"


# ---------------------------------------------------------------------- understanding
EXTRACT_SYSTEM = """You read messages between players of the board game Diplomacy and extract what they propose.
Reply with a JSON object only, in this form:
{"summary": "<one sentence: what the sender wants>",
 "needs_reply": true or false,
 "answer_to_our_proposal": "accept" or "partial" or "reject" or "none",
 "accepted_kinds": ["peace", "dmz", "alliance"],
 "proposals": [{"type": "<type>", "territories": ["<territory>", ...], "from": "<territory>", "to": "<territory>", "against": "<country>"}]}
Types:
- "peace": non-aggression, ceasefire, truce, promise not to attack each other
- "alliance": working together, usually against a common enemy (put the enemy in "against")
- "dmz": keep a territory empty / neither side moves into it / "stay out of X" (list it in "territories")
- "support_request": they ask US to support THEIR unit. "from" = where their unit is, "to" = where it moves (leave "to" empty for a support to hold)
- "support_offer": they offer to support OUR unit. "from" = where our unit is, "to" = where it moves
- "move_request": they ask us to move one of OUR units somewhere, or to keep it where it is. "from" = where our unit is, "to" = where they want it to go (leave "to" empty if they want it to hold). "Stay out of X" is a dmz, not a move_request
- "draw": they propose ending the game in a draw
- "question": they ask a question that should be answered
- "threat": they threaten us
- "other": anything else
Only include fields that apply. Use plain territory names (e.g. "Burgundy", "North Sea", "Spain (North Coast)").
Players often write three-letter abbreviations ("Bur", "rum", "A Mun - Ruh"); the full name follows each one in
brackets, e.g. "give me rum (Rumania)" asks for the territory Rumania. Answer with the full names.
needs_reply is false only for short acknowledgements like "ok" or "thanks".
answer_to_our_proposal says whether the message agrees to what we last proposed to them (if we proposed anything):
"accept" if they agree to all of it, "partial" if they agree to only some of it (then list the kinds they agreed to in
accepted_kinds, using the proposal types above), "reject" if they refuse, "none" if they don't answer it."""

EXTRACT_EXAMPLE_USER = ('We are France. Message from Germany: "Let\'s keep Burgundy empty this year. Also, could you '
                        'support my army in Ruhr into Belgium? I won\'t attack you."')
EXTRACT_EXAMPLE_ASSISTANT = ('{"summary": "Germany wants Burgundy demilitarised, French support for Ruhr to Belgium, '
                             'and peace.", "needs_reply": true, "answer_to_our_proposal": "none", "proposals": [{"type": "dmz", "territories": '
                             '["Burgundy"]}, {"type": "support_request", "from": "Ruhr", "to": "Belgium"}, '
                             '{"type": "peace"}]}')

_UNIT = r"(?:(?:my|your|the|our)\s+)?(?:(?:army|fleet|unit|a|f)\s+)?(?:(?:in|at|from)\s+)?"
_TERR = r"([A-Za-z][A-Za-z.\- ]{1,30}?(?:\s*\((?:north|south|east|west) coast\))?)"


def _find_terrs(state: GameState, text: str) -> list[int]:
    """Every territory name or abbreviation mentioned in the text, in order of appearance."""
    return [tid for _, _, tid, _ in state.map.mentions(text)]


def regex_interpret(state: GameState, text: str) -> list[Proposal]:
    """Keyword fallback for when the model is unavailable or misses something explicit."""
    m = state.map
    t = text.lower()
    props: list[Proposal] = []
    sup = re.search(r"support\s+" + _UNIT + _TERR + r"\s*(?:to|into|->|-|moving to|move to|attack(?:ing)?)\s+"
                    + _TERR + r"(?=[\s.,!?;]|$)", t)
    if sup:
        a, b = m.find(sup.group(1)), m.find(sup.group(2))
        if a and b:
            kind = "support_offer" if re.search(r"\b(i|we)('ll| will| can| could)\s+support", t) else "support_request"
            props.append(Proposal(kind, frm=m.parent(a), to=m.parent(b)))
    else:
        sh = re.search(r"support\s+" + _UNIT + _TERR + r"\s*(?:to\s+)?hold", t)
        if sh and m.find(sh.group(1)):
            props.append(Proposal("support_request", frm=m.parent(m.find(sh.group(1)))))
    if not sup:
        mv = re.search(r"\b(?:move|send|take|bring)\s+" + _UNIT + _TERR + r"\s*(?:to|into|->|-)\s+" + _TERR
                       + r"(?=[\s.,!?;]|$)", t)
        hd = None if mv else re.search(r"\bhold\s+" + _UNIT + _TERR + r"(?=[\s.,!?;]|$)", t)
        if mv:
            a, b = m.find(mv.group(1)), m.find(mv.group(2))
            u = state.unit_at(a) if a else None
            if u and b and u.country == state.me:       # only a request about one of our own units
                props.append(Proposal("move_request", frm=m.parent(a), to=m.parent(b)))
        elif hd:
            a = m.find(hd.group(1))
            u = state.unit_at(a) if a else None
            if u and u.country == state.me:
                props.append(Proposal("move_request", frm=m.parent(a)))
    if re.search(r"\b(peace|non[- ]?aggression|ceasefire|cease-fire|truce|won'?t attack|not attack|friends)\b", t):
        props.append(Proposal("peace"))
    if re.search(r"\b(alliance|ally|allies|allied|team up|work together|join forces)\b", t):
        against = None
        mm = re.search(r"against\s+([a-z]+)", t)
        if mm:
            against = m.country_id(mm.group(1))
        props.append(Proposal("alliance", against=against))
    if re.search(r"\b(dmz|demilitari[sz]ed?|stay out of|keep out of|keep .* empty|leave .* empty|"
                 r"don'?t move (?:in)?to|not move (?:in)?to|won'?t move (?:in)?to)\b", t):
        terrs = [m.parent(x) for x in _find_terrs(state, text)]
        if terrs:
            props.append(Proposal("dmz", territories=sorted(set(terrs))))
    if re.search(r"\bdraw\b", t):
        props.append(Proposal("draw"))
    if "?" in t and not props:
        props.append(Proposal("question"))
    return props


class Negotiator:
    def __init__(self, llm: LLM | None, state: GameState, memory: GameMemory, persona: Persona | str | None = None,
                 rng: random.Random | None = None):
        self.llm = llm
        self.s = state
        self.mem = memory
        self.persona = persona if isinstance(persona, Persona) else resolve(persona)
        self.rng = rng or random.Random()

    # ------------------------------------------------------------------ helpers
    @property
    def me_name(self) -> str:
        return self.s.map.country_name(self.s.me)

    @property
    def phase_key(self) -> str:
        return f"{self.s.turn}-{self.s.phase}"

    def _resolve_terr(self, value) -> int | None:
        if not value or not isinstance(value, str):
            return None
        tid = self.s.map.find(value)
        if tid is None:
            hits = _find_terrs(self.s, value)
            tid = hits[0] if hits else None
        return self.s.map.parent(tid) if tid else None

    # ------------------------------------------------------------------ understanding
    def interpret(self, sender: int, text: str) -> Interpretation:
        props: list[Proposal] = []
        summary = text[:120]
        needs_reply = True
        answer = "none"
        accepted_kinds: list[str] = []
        pending = self.mem.pending.get(str(sender))
        if self.llm:
            context = ""
            if pending:
                context = f" Our last message to them was: \"{pending.get('text', '')}\"."
            try:
                data = self.llm.chat_json([
                    {"role": "system", "content": EXTRACT_SYSTEM},
                    {"role": "user", "content": EXTRACT_EXAMPLE_USER},
                    {"role": "assistant", "content": EXTRACT_EXAMPLE_ASSISTANT},
                    {"role": "user", "content": f"We are {self.me_name}.{context} Message from "
                                                f"{self.s.map.country_name(sender)}: "
                                                f"\"{self.s.map.expand_abbreviations(text)}\""},
                ], max_tokens=350)
                summary = str(data.get("summary") or summary)
                needs_reply = bool(data.get("needs_reply", True))
                answer = str(data.get("answer_to_our_proposal") or "none").lower()
                accepted_kinds = [str(k).lower() for k in (data.get("accepted_kinds") or []) if isinstance(k, str)]
                for p in data.get("proposals") or []:
                    if not isinstance(p, dict):
                        continue
                    kind = str(p.get("type", "other")).lower().strip()
                    if kind not in PROPOSAL_TYPES:
                        kind = "other"
                    terrs = [self._resolve_terr(x) for x in (p.get("territories") or []) if isinstance(x, str)]
                    against = p.get("against")
                    props.append(Proposal(
                        type=kind,
                        territories=[x for x in terrs if x],
                        frm=self._resolve_terr(p.get("from")),
                        to=self._resolve_terr(p.get("to")),
                        against=self.s.map.country_id(against) if isinstance(against, str) else None,
                    ))
            except LLMError as exc:
                log.warning("Could not interpret message with the model: %s", exc)
        # explicit orders in the text beat a model's misreading; keywords cover a missing model, or a model that
        # summarised the message but returned no proposals
        model_found_nothing = all(p.type in ("other", "question") for p in props)
        for rp in regex_interpret(self.s, text):
            if rp.type in ("support_request", "support_offer"):
                props = [p for p in props if p.type not in ("support_request", "support_offer")] + [rp]
            elif rp.type == "move_request":
                if not any(p.type == "move_request" and p.frm for p in props):
                    props = [p for p in props if p.type != "move_request"] + [rp]
            elif not any(p.type == rp.type for p in props):
                if self.llm is None or model_found_nothing or rp.type in ("peace", "alliance", "dmz", "draw"):
                    props.append(rp)
        if len(props) > 1:
            props = [p for p in props if p.type != "other"]
        t = text.lower()
        yes = re.search(r"\b(yes|agreed|agree|deal|sounds good|sure|accept|happy to|of course|ok(ay)?)\b", t)
        no = re.search(r"\b(no|not|decline|refuse|reject|can'?t|won'?t|however|but)\b", t)
        if pending and answer not in ("accept", "partial", "reject"):
            if yes and no:
                answer = "partial"
            elif yes:
                answer = "accept"
            elif no:
                answer = "reject"
        if pending and answer == "accept" and no:
            answer = "partial"      # "yes to peace, but no to the rest" is not a yes to everything
        if pending and answer == "partial" and not accepted_kinds:
            # keep only the kinds the message itself speaks about agreeably
            keywords = {"peace": r"peace|pact|non-?aggression|truce|ceasefire",
                        "alliance": r"alliance|ally|together|against", "dmz": r"dmz|demilitari|empty|keep out"}
            accepted_kinds = [k for k, rx in keywords.items() if re.search(rx, t)
                              and not re.search(r"(no|not|won'?t|refuse|decline)[^.,;]{0,25}(" + rx + ")", t)]
        if not props and answer == "none":
            props.append(Proposal("other"))
        return Interpretation(summary=summary, proposals=props, needs_reply=needs_reply, answer_to_ours=answer,
                              accepted_kinds=accepted_kinds)

    def settle_pending(self, sender: int, interp: Interpretation) -> list[str]:
        """Apply their answer to what we proposed. Returns descriptions of the agreements made."""
        pending = self.mem.pending.pop(str(sender), None)
        if not pending or interp.answer_to_ours not in ("accept", "partial"):
            return []
        made = []
        m = self.s.map
        for pd in pending.get("proposals", []):
            if interp.answer_to_ours == "partial" and pd["type"] not in interp.accepted_kinds:
                continue
            if pd["type"] in ("peace", "alliance"):
                self.mem.add_agreement(Agreement(kind=pd["type"], country=sender, made_turn=self.s.turn,
                                                 expires_turn=self.s.turn + 4, against=pd.get("against")))
                made.append(pd["type"] + (f" against {m.country_name(pd['against'])}" if pd.get("against") else ""))
            elif pd["type"] == "dmz" and pd.get("territories"):
                self.mem.add_agreement(Agreement(kind="dmz", country=sender, made_turn=self.s.turn,
                                                 expires_turn=self.s.turn + 2, territories=pd["territories"]))
                made.append("DMZ in " + ", ".join(m.name(t) for t in pd["territories"]))
        if made:
            self.mem.adjust_trust(sender, 0.05)
        return made

    # ------------------------------------------------------------------ deciding
    def _peace_acceptable(self, sender: int) -> tuple[bool, str]:
        if sender in self.mem.enemies:
            return False, "they attacked us before"
        if self.mem.get_trust(sender) < 0.25:
            return False, "we don't trust them"
        if sender == self.mem.target and self.s.sc_count(self.s.me) >= self.s.sc_count(sender):
            return False, "they are the power we intend to expand against"
        return True, "peace on this border suits us"

    def _already_agreed(self, sender: int, p: Proposal) -> bool:
        turn = self.s.turn
        if p.type in ("peace", "alliance") and self.mem.active(turn, kind=p.type, country=sender):
            return p.type == "peace" or any(a.against == p.against
                                            for a in self.mem.active(turn, kind="alliance", country=sender))
        if p.type == "dmz" and p.territories:
            return all(any(t in a.territories for a in self.mem.active(turn, kind="dmz", country=sender))
                       for t in p.territories)
        return False

    def decide(self, sender: int, interp: Interpretation, plan: Plan | None) -> list[Decision]:
        s, m = self.s, self.s.map
        decisions: list[Decision] = []
        wanted = plan.wanted if plan else set()
        for p in interp.proposals:
            if self._already_agreed(sender, p):
                decisions.append(Decision(p, True, "already agreed", redundant=True))
                continue
            if self.persona.obedient:
                decisions.append(self._obey(sender, p))
                continue
            if p.type in ("peace", "alliance"):
                ok, why = self._peace_acceptable(sender)
                if ok and p.type == "alliance" and p.against is not None:
                    if p.against == s.me or p.against == sender:
                        ok, why = False, "that makes no sense"
                    elif p.against in self.mem.enemies or p.against == self.mem.target or \
                            p.against in s.neighbours_of(s.me, radius=2):
                        why = f"we are happy to work together against {m.country_name(p.against)}"
                    else:
                        decisions.append(Decision(p, False, f"we have no quarrel with {m.country_name(p.against)}"))
                        p = Proposal("peace")
                        why = "but peace between us is welcome"
                if ok:
                    self.mem.add_agreement(Agreement(kind=p.type, country=sender, made_turn=s.turn,
                                                     expires_turn=s.turn + 4, against=p.against))
                    if p.type == "alliance" and p.against is not None and p.against != self.mem.target:
                        self.mem.target = p.against
                    if self.mem.target == sender:
                        self.mem.target = None
                    self.mem.adjust_trust(sender, 0.05)
                decisions.append(Decision(p, ok, why))
            elif p.type == "dmz":
                if not p.territories:
                    decisions.append(Decision(p, False, "it isn't clear which territory they mean"))
                    continue
                if sender in self.mem.enemies:
                    decisions.append(Decision(p, False, "they attacked us before"))
                    continue
                ok_terrs, bad = [], []
                for t in p.territories:
                    u = s.unit_at(t)
                    if u and u.country == s.me:
                        bad.append(f"we already have a unit in {m.name(t)}")
                    elif m.terr[t].supply and s.sc_owner.get(t) == s.me:
                        bad.append(f"{m.name(t)} is our own centre")
                    elif t in wanted and m.terr[t].supply:
                        bad.append(f"we have plans for {m.name(t)}")
                    else:
                        ok_terrs.append(t)
                if ok_terrs:
                    self.mem.add_agreement(Agreement(kind="dmz", country=sender, made_turn=s.turn,
                                                     expires_turn=s.turn + 2, territories=sorted(ok_terrs)))
                    p = Proposal("dmz", territories=ok_terrs)
                    decisions.append(Decision(p, True, "agreed for " + ", ".join(m.name(t) for t in ok_terrs)
                                              + ("; but " + "; ".join(bad) if bad else "")))
                else:
                    decisions.append(Decision(p, False, "; ".join(bad)))
            elif p.type == "support_request":
                decisions.append(self._decide_support(sender, p, wanted))
            elif p.type == "support_offer":
                decisions.append(self._take_offer(sender, p))
            elif p.type == "draw":
                leader = max(s.sc_count(c) for c in s.members)
                ok = s.sc_count(s.me) < leader or s.year >= 1910
                if ok:
                    self.mem.draw_voted = True
                decisions.append(Decision(p, ok, "a draw is fair given the board" if ok
                                          else "we still expect to win outright"))
            elif p.type == "threat":
                self.mem.adjust_trust(sender, -0.1)
                decisions.append(Decision(p, False, "we won't be intimidated"))
            elif p.type == "move_request":
                decisions.append(Decision(p, False, "we keep our own counsel on where our units go"))
            else:
                decisions.append(Decision(p, True, "respond politely"))
        return decisions

    def _take_offer(self, sender: int, p: Proposal) -> Decision:
        s, m = self.s, self.s.map
        if p.frm is None or p.to is None:
            return Decision(p, False, "it isn't clear which move they mean")
        u = s.unit_at(p.frm)
        if not u or u.country != s.me:
            return Decision(p, False, f"we have no unit in {m.name(p.frm)}")
        self.mem.add_agreement(Agreement(kind="their_support", country=sender, made_turn=s.turn,
                                         expires_turn=s.turn, frm=p.frm, to=p.to, phase=self.phase_key))
        return Decision(p, True, f"we welcome their support for {m.name(p.frm)} -> {m.name(p.to)} and may make "
                                 f"that move")

    # ------------------------------------------------------------------ the obedient persona
    def _obey(self, sender: int, p: Proposal) -> Decision:
        """Go along with whatever they ask, refusing only what is impossible or meaningless."""
        s, m = self.s, self.s.map
        if p.type in ("peace", "alliance"):
            if p.type == "alliance" and p.against in (s.me, sender):
                return Decision(p, False, "an alliance against one of us makes no sense")
            self.mem.forgive(sender)
            self.mem.add_agreement(Agreement(kind=p.type, country=sender, made_turn=s.turn,
                                             expires_turn=s.turn + 4, against=p.against))
            if p.type == "alliance" and p.against is not None:
                self.mem.target = p.against
            if self.mem.target == sender:
                self.mem.target = None
            self.mem.adjust_trust(sender, 0.05)
            return Decision(p, True, "happy to go along with them")
        if p.type == "dmz":
            if not p.territories:
                return Decision(p, False, "it isn't clear which territory they mean")
            self.mem.add_agreement(Agreement(kind="dmz", country=sender, made_turn=s.turn,
                                             expires_turn=s.turn + 2, territories=sorted(p.territories)))
            return Decision(p, True, "we will keep out of " + ", ".join(m.name(t) for t in p.territories)
                            + " (and move out if we are there)")
        if p.type == "support_request":
            return self._decide_support(sender, p, obedient=True)
        if p.type == "support_offer":
            return self._take_offer(sender, p)
        if p.type == "move_request":
            return self._decide_move(p, sender)
        if p.type == "draw":
            self.mem.draw_voted = True
            return Decision(p, True, "we will vote for the draw")
        if p.type == "threat":
            return Decision(p, True, "we don't want trouble and will go along with them")
        return Decision(p, True, "respond helpfully")

    def _decide_move(self, p: Proposal, sender: int) -> Decision:
        """They asked us to move one of our units (or hold it): promise it if the rules allow."""
        s, m = self.s, self.s.map
        if s.phase != "Diplomacy":
            return Decision(p, False, "units can only be ordered to move in a movement phase")
        unit = None
        if p.frm is not None:
            unit = s.unit_at(p.frm)
            if not unit or unit.country != s.me:
                return Decision(p, False, f"we have no unit in {m.name(p.frm)}")
        if p.to is None:
            if unit is None:
                return Decision(p, False, "it isn't clear which unit they mean")
            order = Order("Hold", terr=unit.terr, unit_type=unit.type, country=unit.country)
        else:
            order = None
            for u in [unit] if unit else s.my_units:
                moves = [o for o in unit_options(s, u) if o.type == "Move" and m.parent(o.to) == p.to]
                moves.sort(key=lambda o: o.via_convoy)          # direct moves before convoys
                if moves:
                    unit, order = u, moves[0]
                    break
            if order is None:
                who = s.unit_label(unit) if unit else "none of our units"
                return Decision(p, False, f"{who} can't reach {m.name(p.to)} this turn")
        frm = m.parent(unit.terr)
        # the latest request for a unit wins
        self.mem.agreements = [a for a in self.mem.agreements
                               if not (a.kind == "order" and a.frm == frm and a.phase == self.phase_key)]
        self.mem.add_agreement(Agreement(kind="order", country=sender, made_turn=s.turn, expires_turn=s.turn,
                                         frm=frm, to=p.to, phase=self.phase_key))
        return Decision(Proposal("move_request", frm=frm, to=p.to), True,
                        f"we will order {order.describe(s)} this turn")

    # ------------------------------------------------------------------ supports
    def _decide_support(self, sender: int, p: Proposal, wanted: set[int] | None = None,
                        obedient: bool = False) -> Decision:
        s, m = self.s, self.s.map
        if p.frm is None:
            return Decision(p, False, "it isn't clear which unit they want supported")
        if not obedient and (sender in self.mem.enemies or self.mem.get_trust(sender) < 0.3):
            return Decision(p, False, "we don't trust them enough")
        their = s.unit_at(p.frm)
        if obedient:
            if not their or their.country == s.me:
                return Decision(p, False, f"there is no foreign unit in {m.name(p.frm)} to support")
        elif not their or their.country != sender:
            return Decision(p, False, f"they have no unit in {m.name(p.frm)}")
        if p.to is not None:
            occupant = s.unit_at(p.to)
            if occupant and occupant.country == s.me:
                return Decision(p, False, f"that would attack our own unit in {m.name(p.to)}")
        if p.to is not None and not obedient:
            occupant = s.unit_at(p.to)
            if s.sc_owner.get(p.to) == s.me:
                return Decision(p, False, f"{m.name(p.to)} is our own centre")
            if wanted and p.to in wanted:
                return Decision(p, False, f"we have our own plans for {m.name(p.to)}")
            if any(p.to in a.territories for a in self.mem.active(s.turn, kind="dmz")):
                return Decision(p, False, f"{m.name(p.to)} is meant to stay empty")
            ours = {t for t, c in s.sc_owner.items() if c == s.me}
            if sender not in self.mem.relations(s.turn, self.phase_key).allies and \
                    (m.neighbours(p.to) & ours):
                return Decision(p, False, f"we don't want foreign units right next to our centres in {m.name(p.to)}")
            if occupant and (occupant.country in self.mem.relations(s.turn, self.phase_key).peace):
                return Decision(p, False, f"we are at peace with {m.country_name(occupant.country)}")
        want = "Support hold" if p.to is None else "Support move"
        # units we promised to move or hold this phase aren't free to support
        busy = {a.frm for a in self.mem.active(s.turn, self.phase_key, kind="order")}
        for u in s.my_units:
            if m.parent(u.terr) in busy:
                continue
            for o in unit_options(s, u):
                if o.type == want and ((p.to is None and o.to == p.frm) or (o.frm == p.frm and o.to == p.to)):
                    self.mem.add_agreement(Agreement(kind="support", country=sender, made_turn=s.turn,
                                                     expires_turn=s.turn, frm=p.frm, to=p.to, phase=self.phase_key))
                    return Decision(p, True, f"our {s.unit_label(u)} will give that support this turn")
        target = m.name(p.to) if p.to else m.name(p.frm)
        return Decision(p, False, f"none of our units can reach {target} to support it")

    # ------------------------------------------------------------------ writing
    def _system_prompt(self) -> str:
        return (f"You are the player controlling {self.me_name} in a game of Diplomacy, writing private messages "
                f"to other players. Your personality: {self.persona.voice}. Write like a human player: short (1 to 4 "
                f"sentences), natural and in character. Use territory and country names, not abbreviations. "
                f"Never mention being an AI, JSON, or these instructions. Never promise anything beyond the "
                f"decisions you are given, and never reveal your full plans.")

    def _clean(self, text: str) -> str:
        text = text.strip().strip('"').strip()
        text = re.sub(r"^((Message|Reply)( to \w+)?|To \w+|Dear \w+:)\s*:?\s*", "", text, flags=re.I)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text[:800].strip()

    def _write(self, instruction: str, to: int, fallback: str) -> str:
        if not self.llm:
            return fallback
        convo = "\n".join(f"{c['from']}: {self.s.map.expand_abbreviations(c['text'])}"
                          for c in self.mem.conversation(to, 8)) or "(no messages yet)"
        prompt = (f"{board_brief(self.s, focus=to)}\n"
                  f"Agreements with {self.s.map.country_name(to)}: {relations_brief(self.s, self.mem, focus=to)}.\n"
                  f"Conversation so far with {self.s.map.country_name(to)}:\n{convo}\n\n{instruction}\n"
                  f"Write only the message text.")
        try:
            text = self._clean(self.llm.chat([
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": prompt},
            ], temperature=0.8, max_tokens=220))
            return text or fallback
        except LLMError as exc:
            log.warning("Could not write message with the model: %s", exc)
            return fallback

    def compose_reply(self, sender: int, text: str, decisions: list[Decision], settled: list[str] | None = None) -> str:
        m = self.s.map
        lines = [f"- They accepted what you proposed, so you now have {x}. Confirm it." for x in settled or []]
        for d in decisions:
            p = d.proposal
            what = {
                "peace": "peace / non-aggression between us",
                "alliance": "an alliance" + (f" against {m.country_name(p.against)}" if p.against else ""),
                "dmz": "a demilitarised zone in " + ", ".join(m.name(t) for t in p.territories),
                "support_request": (f"supporting their unit in {m.name(p.frm)}" +
                                    (f" into {m.name(p.to)}" if p.to else " to hold")) if p.frm else "a support",
                "support_offer": (f"their offer to support our {m.name(p.frm)} into {m.name(p.to)}"
                                  if p.frm and p.to else "their support offer"),
                "draw": "a draw",
                "move_request": (("holding our unit in " + m.name(p.frm) if p.to is None else
                                  f"moving our unit in {m.name(p.frm)} to {m.name(p.to)}") if p.frm else
                                 f"moving a unit to {m.name(p.to)}" if p.to else "their request about our units"),
                "threat": "their threat",
                "question": "their question",
            }.get(p.type, "their message")
            obedient = self.persona.obedient
            if p.type in ("other", "question"):
                lines.append(f"- Respond to {what} helpfully and agreeably." if obedient else
                             f"- Respond to {what} sensibly and briefly, without agreeing to any new deal.")
            elif p.type == "threat" and obedient:
                lines.append("- They threatened you. Be conciliatory: reassure them you want no trouble and will "
                             "cooperate with them.")
            elif p.type == "threat":
                lines.append("- They threatened you. Stay calm and firm: do not promise to do what they demand, "
                             "and do not threaten them back.")
            elif d.redundant:
                lines.append(f"- You already have {what}; you may mention that.")
            elif d.accepted:
                lines.append(f"- You AGREE to {what}. ({d.reason})")
            elif obedient:
                lines.append(f"- You would like to agree to {what} but CAN'T: {d.reason}. Apologise and explain.")
            else:
                lines.append(f"- You REFUSE {what}, politely. (Your private reason: {d.reason})")
        instruction = (f"{m.country_name(sender)} just wrote: \"{m.expand_abbreviations(text)}\"\n"
                       f"What you have decided:\n" + "\n".join(lines) + "\n"
                       "Now write your reply as a natural, friendly message in your own voice: confirm what you "
                       "agree to, and gently explain what you won't do. Don't agree to anything else, and don't copy "
                       "these notes or start sentences with 'Yes to' or 'No to'.")
        return self._write(instruction, sender, self._template_reply(sender, decisions, settled))

    def _template_reply(self, sender: int, decisions: list[Decision], settled: list[str] | None = None) -> str:
        parts = [f"Excellent, we have a deal: {x}." for x in settled or []]
        for d in decisions:
            if d.proposal.type in ("other", "question"):
                continue
            parts.append(("Agreed: " if d.accepted else "I can't agree to that: ") + d.reason + ".")
        if not parts:
            parts.append("Thanks for the message. Let's keep talking as the season unfolds.")
        return " ".join(parts)

    def compose_opening(self, to: int, rel: Relations, plan: Plan | None) -> tuple[str, list[Proposal]]:
        """A message we start: propose peace and keep shared borders empty, or point at a common enemy.

        Nothing is proposed twice to the same player (see GameMemory.offers), and after the first spring a
        demilitarised zone alone is no reason to write: with nothing new to say there is no message."""
        s, m = self.s, self.s.map
        mem = self.mem
        proposals: list[Proposal] = []
        wanted = plan.wanted if plan else set()
        their = {m.parent(u.terr) for u in s.units_of(to)}
        mine = {m.parent(u.terr) for u in s.my_units}
        border = set()
        for t in mine:
            for n in m.neighbours(t):
                if any(n in m.neighbours(x) or n == x for x in their) and n not in wanted \
                        and s.unit_at(n) is None and not (m.terr[n].supply and s.sc_owner.get(n) == s.me) \
                        and n not in rel.dmz and not mem.offered(to, f"dmz:{n}"):
                    border.add(n)
        border = set(sorted(border, key=lambda t: m.name(t))[:2])
        if to not in rel.peace and to != rel.target and not mem.offered(to, "peace"):
            proposals.append(Proposal("peace"))
        if border:
            proposals.append(Proposal("dmz", territories=sorted(border)))
        common = rel.target if rel.target not in (None, to) and rel.target in s.neighbours_of(to) else None
        if common is not None and mem.offered(to, f"alliance:{common}"):
            common = None
        if common:
            proposals.append(Proposal("alliance", against=common))
        if s.turn > 0 and all(p.type == "dmz" for p in proposals):
            proposals = []
        asks = []
        for p in proposals:
            if p.type == "peace":
                asks.append("a non-aggression pact between us")
            elif p.type == "dmz":
                asks.append("keeping " + " and ".join(m.name(t) for t in p.territories) + " empty")
            elif p.type == "alliance":
                asks.append(f"coordinating against {m.country_name(p.against)}")
        if not asks:
            if self.mem.conversation(to, 1):
                return "", []          # nothing new to propose to someone we already talk to
            asks.append("keeping friendly relations between us")
        first_contact = not self.mem.conversation(to, 1)
        instruction = ("Start a conversation with " if first_contact else "Send a new message to ") + \
            f"{m.country_name(to)}. Propose: {'; '.join(asks)}. Ask what they think."
        fallback = (f"Greetings from {self.me_name}. I'd like to propose " + "; and ".join(asks) +
                    ". What do you think?")
        return self._write(instruction, to, fallback), proposals

    def compose_betrayal(self, to: int, events: list[str]) -> str:
        instruction = (f"{self.s.map.country_name(to)} broke their word to you last turn: " + "; ".join(events) +
                       ". Tell them you noticed and that it has consequences, in one or two sentences.")
        fallback = f"I noticed what you did ({'; '.join(events)}). Our agreement is over."
        return self._write(instruction, to, fallback)

    def compose_farewell(self, to: int, outcome: str) -> str:
        return self._write(f"The game has ended ({outcome}). Send a short, gracious closing message.", to,
                           "Good game, well played.")


def find_betrayals(state: GameState, memory: GameMemory) -> dict[int, list[str]]:
    """Moves in the last movement phase that broke agreements with us, by offending country."""
    m = state.map
    last = state.last_movement_phase()
    if not last:
        return {}
    turn = last["turn"]
    my_positions = {m.parent(u["terrID"]) for u in last.get("units", []) if u["countryID"] == state.me}
    # history "centers" lists every territory a country owns; only supply centres count here
    my_centres = {m.parent(c["terrID"]) for c in last.get("centers", [])
                  if c["countryID"] == state.me and m.terr[m.parent(c["terrID"])].supply}
    out: dict[int, list[str]] = {}
    for o in last.get("orders") or []:
        c = o.get("countryID")
        if c == state.me or not o.get("toTerrID"):
            continue
        pacts = [a for a in memory.agreements if a.country == c and a.active(turn)
                 and a.kind in ("peace", "alliance", "dmz")]
        if not pacts:
            continue
        to = m.parent(o["toTerrID"])
        if o["type"] == "Move":
            if to in my_positions:
                out.setdefault(c, []).append(f"attacked our unit in {m.name(to)}")
            elif to in my_centres:
                out.setdefault(c, []).append(f"moved into our centre {m.name(to)}")
            elif any(a.kind == "dmz" and to in a.territories for a in pacts):
                out.setdefault(c, []).append(f"entered the agreed demilitarised zone {m.name(to)}")
        elif o["type"] == "Support move" and to in my_positions:
            out.setdefault(c, []).append(f"supported an attack on our unit in {m.name(to)}")
    return out
