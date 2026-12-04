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
from collections.abc import Callable
from dataclasses import dataclass, field

from .llm import LLM, LLMError
from .memory import Agreement, GameMemory
from .orders import Order, unit_options
from .personas import Persona, resolve
from .state import GameState
from .strategy import ORDER_ACTIONS, Plan, Planner, Relations, aim_ok, order_for

log = logging.getLogger(__name__)

PROPOSAL_TYPES = ("peace", "alliance", "dmz", "support_request", "support_offer", "order", "directive", "draw",
                  "plans", "question", "threat", "other")
DIRECTIVE_ACTIONS = ("attack", "avoid", "take", "defend", "cancel")


@dataclass
class Proposal:
    type: str
    territories: list[int] = field(default_factory=list)
    frm: int | None = None      # supports: the supported unit; orders: the unit our unit supports or convoys
    to: int | None = None
    against: int | None = None
    text: str = ""              # the message it came from, in the sender's own words
    unit: int | None = None     # orders: our unit (None: whichever of ours can do it)
    action: str | None = None   # orders: one of strategy.ORDER_ACTIONS; directives: one of DIRECTIVE_ACTIONS
    exclusive: bool = False     # attack directives: that power only ("attack Italy only")
    also: bool = False          # attack directives: as well as the earlier goals ("attack Germany too")


def as_order(p: Proposal) -> Proposal:
    """The older "move_request" (frm = our unit, to = destination or None to hold) as an order."""
    if p.type == "move_request":
        return Proposal("order", unit=p.frm, action="move" if p.to else "hold", to=p.to)
    return p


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
    orders: list[str] = field(default_factory=list)   # the orders we promised, described for the reply


# ---------------------------------------------------------------------- briefing text
def without_order_lists(text: str) -> str:
    """One of our replies without the orders listed under it ("Orders: ...", "Plan this turn: ..."): they belong to
    the turn it was sent, and a model shown them takes them for something asked now."""
    return re.split(r"\n\n(?:Orders|Plan this turn): ", text)[0]


def turn_label(turn: int | None, phase: str | None = None) -> str:
    """A game turn number as players say it: 0 is "Spring 1901", 3 is "Autumn 1902". webDiplomacy has no turn of
    its own for winter: an autumn turn's Builds phase is it, so with phase "Builds" turn 1 is "Winter 1901"."""
    if turn is None or turn < 0:
        return "earlier"
    season = "Winter" if phase == "Builds" else "Spring" if turn % 2 == 0 else "Autumn"
    return f"{season} {1901 + turn // 2}"


def board_brief(state: GameState, focus: int | None = None, everyone: bool = False) -> str:
    """The turn, the standings, and our units and centres and the focus power's (every power's with `everyone`)."""
    m = state.map
    lines = [f"It is {state.turn_text} ({state.phase} phase). You are {m.country_name(state.me)}. "
             f"{m.sc_target} supply centres win."]
    standings = sorted(((state.sc_count(c), m.country_name(c)) for c in state.members), reverse=True)
    lines.append("Supply centres: " + ", ".join(f"{name} {n}" for n, name in standings) + ".")
    shown = [state.me] + ([focus] if focus and focus != state.me else [])
    if everyone:
        shown += sorted((c for c in state.members if c not in shown and (state.units_of(c) or state.sc_count(c))),
                        key=m.country_name)
    for c in shown:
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
        elif a.kind == "directive":
            out.append(f"{who} asked you to {directive_text(state, a.action, a.against, a.territories, a.exclusive)}"
                       " until they say otherwise, and you agreed")
        elif a.kind == "order" and a.frm is not None:
            out.append(f"{who} asked you to {order_text(state, a.action or ('move' if a.to else 'hold'), a.frm, a.to, a.helped)}"
                       " this turn, and you agreed")
    for c in memory.enemies:
        if focus is None or c == focus:
            out.append(f"{m.country_name(c)} has attacked you and is not to be trusted")
    return "; ".join(out) if out else "no agreements yet"


def _order_effect(state: GameState, o: Order) -> str:
    """What an order of ours does to other powers, in brackets: whose centre a move takes, whose unit it hits."""
    m = state.map
    if o.type == "Move" and o.to is not None:
        p, bits = m.parent(o.to), []
        occupant = state.unit_at(p)
        if occupant and occupant.country != state.me:
            bits.append(f"attacks {m.country_name(occupant.country)}'s {occupant.type.lower()} there")
        if m.terr[p].supply and state.sc_owner.get(p) != state.me:
            owner = state.sc_owner.get(p)
            bits.append(f"{m.country_name(owner)}'s supply centre" if owner else "an unowned supply centre")
        return f" ({', '.join(bits)})" if bits else ""
    if o.type in ("Support move", "Support hold", "Convoy"):
        where = o.to if o.type == "Support hold" else o.frm
        helped = state.unit_at(where) if where is not None else None
        if helped and helped.country != state.me:
            return f" (helps {m.country_name(helped.country)})"
    return ""


def plan_brief(state: GameState, rel: Relations, plan: Plan) -> str:
    """What we are aiming for and the orders we will give, as things stand: for answering questions about our
    plans with what the bot will really do."""
    m = state.map
    powers = lambda cs: ", ".join(sorted(m.country_name(c) for c in cs))     # noqa: E731
    places = lambda ts: ", ".join(sorted(m.name(t) for t in ts))            # noqa: E731
    own = []
    if rel.target is not None and not rel.spare(rel.target):
        own.append(f"expand against {m.country_name(rel.target)}")
    if rel.held_target is not None:
        own.append(f"expand against {m.country_name(rel.held_target)} later: on hold while players' goals come "
                   f"first")
    aims = [t for t in rel.aims if aim_ok(state, rel, t)]
    if aims:
        own.append(f"go for {places(aims)}")
    goals = []
    if rel.attack:
        goals.append(f"attack {powers(rel.attack)}" + (" and nobody else" if rel.exclusive else ""))
    if rel.spared:
        goals.append(f"leave {powers(rel.spared)} alone")
    if rel.take:
        goals.append(f"take {places(rel.take)}")
    if rel.defend:
        goals.append(f"hold on to {places(rel.defend)}")
    if rel.allies:
        goals.append(f"work with your allies {powers(rel.allies)}")
    if rel.peace - rel.allies:
        goals.append(f"keep the peace with {powers(rel.peace - rel.allies)}")
    if rel.dmz:
        goals.append(f"keep out of {places(rel.dmz)}")
    if rel.enemies:
        goals.append(f"beware of {powers(rel.enemies)}, who attacked you")
    orders = [o.describe(state) + _order_effect(state, o) for o in plan.orders]
    return (f"Your own goals (you chose them and revise them as the game goes on; a player can change them): "
            f"{'; '.join(own) or 'none in particular beyond gaining supply centres'}.\n"
            f"Goals and agreements from players: {'; '.join(goals) or 'none'}.\n"
            f"Your orders for this phase: {'; '.join(orders) or 'none'}.")


def order_text(state: GameState, action: str | None, unit: int | None, to: int | None, helped: int | None) -> str:
    """An order for one of our units in words: "move our unit in Rumania to Budapest"."""
    n = state.map.name
    who = f"our unit in {n(unit)}" if unit else "one of our units"
    if action == "hold":
        return f"hold {who}"
    if action == "leave":
        return f"move {who} out"
    if action == "support":
        what = f"{n(helped)} -> {n(to)}" if to else f"{n(helped)} to hold"
        return f"have {who} support {what}"
    if action == "convoy":
        return f"have {who} convoy {n(helped)} -> {n(to)}"
    return f"move {who} to {n(to)}" if to else f"move {who}"


def directive_text(state: GameState, action: str | None, against: int | None, territories: list[int],
                   exclusive: bool = False) -> str:
    """A standing goal in words: "attack Italy and leave everyone else alone"."""
    m = state.map
    who = m.country_name(against) if against else "them"
    places = " and ".join(m.name(t) for t in territories) or "there"
    if action == "attack":
        return f"attack {who}" + (" and leave everyone else alone" if exclusive else "")
    if action == "avoid":
        return f"leave {who} alone"
    if action == "take":
        return f"take {places}"
    if action == "defend":
        return f"defend {places}"
    if action == "cancel":
        return "call off " + (f"the attack on {who}" if against else f"what they asked about {places}"
                              if territories else "everything they asked for earlier")
    return "do as they ask"


# ---------------------------------------------------------------------- understanding
EXTRACT_SYSTEM = """You read messages between players of the board game Diplomacy and extract what the sender proposes or asks for.
You are given the board (whose units are where), the recent conversation, and the new message.
Reply with a JSON object only, in this form:
{"summary": "<one sentence: what the sender wants>",
 "needs_reply": true or false,
 "answer_to_our_proposal": "accept" or "partial" or "reject" or "none",
 "accepted_kinds": ["peace", "dmz", "alliance"],
 "proposals": [{"type": "<type>", "unit": "<territory>", "action": "<action>", "from": "<territory>", "to": "<territory>", "territories": ["<territory>", ...], "against": "<country>", "exclusive": true or false, "also": true or false}]}
Types:
- "order": they tell us what one of OUR units should do. "unit" is always one of the units listed under "Your units",
  never the sender's or anyone else's; "hold everything" or "all of them" means every one of our units. One proposal
  per unit.
  An order written out for one of our units ("F StP(sc) - Bot" when we have a fleet in St. Petersburg) is a request
  that we give it, even with no other words around it.
  "unit" = where our unit is. "action" is one of:
    "move": "to" = where it goes
    "hold": it stays where it is
    "leave": it moves out of where it is, anywhere ("move out of Denmark", "get out of there"). If they name an area
      to get out of ("out of the Balkans"), list the area's territories in "territories" so it doesn't move within it
    "support": "from" = where the supported unit is (ours or anyone's), "to" = where that unit moves (leave "to" empty for a support to hold)
    "convoy": "from" = where the convoyed army is, "to" = its destination
  A request to support anyone's unit, theirs included, is an order with "action": "support": "Could Marseilles support
  my army in Munich into Burgundy?" is {"type": "order", "unit": "Marseilles", "action": "support", "from": "Munich",
  "to": "Burgundy"}. If they don't say which of our units should give a support or convoy, leave "unit" empty.
- "directive": a general goal for our units rather than an order for one unit. "action" is one of:
    "attack": go after a power ("against" = the power): "attack Italy", "go after Italy", "target Italy", "hit Italy",
      "move on Italy", "war on Italy". "exclusive": true when they want that power and nobody else, which "only
      Italy", "just Italy", "focus on Italy", "concentrate on Italy" and "everything against Italy" all mean; false for
      a plain "attack Italy" or "go after Italy".
      "also": true if it adds to an attack they asked for earlier instead of replacing it ("attack Germany too")
    "avoid": leave a power alone ("against" = the power): "leave Germany alone", "don't attack Germany"
    "take": capture places ("territories")
    "defend": hold on to places ("territories")
    "cancel": call off an earlier goal ("against" or "territories" say which; leave both empty for all of them)
- "support_offer": they offer that THEY will support OUR unit. "from" = our unit, "to" = where it moves
- "peace": non-aggression, ceasefire, truce, promise not to attack each other
- "alliance": working together, usually against a common enemy (put the enemy in "against")
- "dmz": keep a territory empty / neither side moves into it / "stay out of X" (list it in "territories")
- "draw": they propose ending the game in a draw
- "plans": they ask what we will do or why: our orders or moves, plans, goals, intentions or strategy, or ask our
  view on what should be done ("what are your plans?", "where is Vienna going?", "are you attacking me?", "who are
  you going after?", "what should we do about Turkey?"). A question about what we will do, or about strategy, is
  always "plans", never "question".
- "question": any other question that should be answered
- "threat": they threaten us
- "other": anything else
Only include fields that apply. Use plain territory names (e.g. "Burgundy", "North Sea", "Spain (North Coast)").
Give orders only for units the message is about. "Don't go to X", "stay out of X" and "keep away from X" are a "dmz"
for X, not orders: they don't tell any unit to hold.
Players write orders in standard Diplomacy notation. "A" is an army, "F" a fleet. "A-B", "A - B", "A -> B" and "A to B"
all mean the unit in A moves to B, so "swe-fin, nwy-nth" is two moves, not demilitarised zones ("via convoy" after a
move changes nothing). "H" means holds. "S" means supports: a move ("Mar S Par - Bur": the unit in Marseilles supports
the unit in Paris into Burgundy) or a hold ("Par S Mar": Paris supports Marseilles where it is). "C" means convoys
("Eng C Pic - Bel": the fleet in the English Channel convoys the army in Picardy to Belgium). A coast follows its
territory: "StP(sc)", "Spa/nc", "Bul ec". Players write territories as three-letter abbreviations ("Bur", "rum", see the
list below); in the message, the meaning follows each abbreviation and order letter in brackets, e.g. "give me rum
(Rumania)" asks for the territory Rumania and "mar (Marseilles) s (supports) par (Paris)-bur (Burgundy)" is a support.
Answer with the full names.
Read the new message in the light of the conversation: a short reply such as "all of them" completes what we last asked
them, and a correction ("I said X, not Y") replaces their earlier request, so return the corrected request.
needs_reply is false only for short acknowledgements like "ok" or "thanks".
answer_to_our_proposal says whether the message agrees to what we last proposed to them (if we proposed anything):
"accept" if they agree to all of it, "partial" if they agree to only some of it (then list the kinds they agreed to in
accepted_kinds, using the proposal types above), "reject" if they refuse, "none" if they don't answer it."""

EXTRACT_EXAMPLES = [
    ('We are France.\nYour units: F Mid-Atlantic Ocean, A Gascony, A Burgundy.\n'
     'Germany\'s units: A Munich, A Kiel.\nEngland\'s units: F English Channel, A Wales.\n'
     'New message from England: "F MAO (Mid-Atlantic Ocean) C (convoys) A GAS (Gascony) - POR (Portugal), bur (Burgundy) '
     's (supports) mun (Munich)-ruh (Ruhr). and don\'t go to pic (Picardy)"',
     '{"summary": "England wants Mid-Atlantic to convoy Gascony to Portugal, Burgundy to support Munich into Ruhr, and '
     'us to stay out of Picardy.", "needs_reply": true, "answer_to_our_proposal": "none", "proposals": [{"type": '
     '"order", "unit": "Mid-Atlantic Ocean", "action": "convoy", "from": "Gascony", "to": "Portugal"}, {"type": "order", '
     '"unit": "Burgundy", "action": "support", "from": "Munich", "to": "Ruhr"}, {"type": "dmz", "territories": '
     '["Picardy"]}]}'),
    ('We are France.\nYour units: A Paris, A Marseilles, F Brest.\nGermany\'s units: A Ruhr, A Munich, F Kiel.\n'
     'New message from Germany: "Let\'s keep Burgundy empty this year. Also, could you support my army in Ruhr into '
     'Belgium? I won\'t attack you. Where is your fleet headed?"',
     '{"summary": "Germany wants Burgundy demilitarised, French support for Ruhr to Belgium, and peace, and asks '
     'about our plans.", "needs_reply": true, "answer_to_our_proposal": "none", "proposals": [{"type": "dmz", '
     '"territories": ["Burgundy"]}, {"type": "order", "action": "support", "from": "Ruhr", "to": "Belgium"}, '
     '{"type": "peace"}, {"type": "plans"}]}'),
    ('We are Italy.\nYour units: A Rumania, A Trieste, F Naples, F Greece.\nRussia\'s units: A Galicia, F Sevastopol.\n'
     'Recent messages between us (oldest first):\nRussia: get out of the balkans\n'
     'Italy: Happy to help, but which units do you mean?\n'
     'New message from Russia: "all of them. and rum (Rumania)-bud (Budapest), use tri (Trieste) to support it"',
     '{"summary": "Russia wants our Balkan units out, and Rumania to Budapest supported by Trieste.", '
     '"needs_reply": true, "answer_to_our_proposal": "none", "proposals": [{"type": "order", "unit": "Greece", '
     '"action": "leave", "territories": ["Serbia", "Bulgaria", "Rumania", "Greece", "Albania"]}, {"type": "order", "unit": "Rumania", "action": "move", "to": "Budapest"}, {"type": "order", '
     '"unit": "Trieste", "action": "support", "from": "Rumania", "to": "Budapest"}]}'),
    ('We are Austria.\nYour units: A Trieste, A Vienna, F Smyrna.\nItaly\'s units: A Venice, F Naples.\n'
     'New message from Russia: "attack italy only, and take ven (Venice)"',
     '{"summary": "Russia wants us to attack Italy and nobody else, and to take Venice.", "needs_reply": true, '
     '"answer_to_our_proposal": "none", "proposals": [{"type": "directive", "action": "attack", "against": "Italy", '
     '"exclusive": true}, {"type": "directive", "action": "take", "territories": ["Venice"]}]}'),
]

class Negotiator:
    def __init__(self, llm: LLM | None, state: GameState, memory: GameMemory, persona: Persona | str | None = None,
                 rng: random.Random | None = None, plan_seed: int | None = None,
                 plan_with: Callable[[Relations], Plan] | None = None):
        self.llm = llm      # reads every message; writes replies (plain templates without it)
        self.s = state
        self.mem = memory
        self.persona = persona if isinstance(persona, Persona) else resolve(persona)
        self.rng = rng or random.Random()
        self.plan_seed = plan_seed      # the seed the bot plans with, so a plan we describe is the one it orders
        # the bot's own planner (policy network or heuristic); the heuristic one when not given
        self.plan_with = plan_with or (lambda rel: Planner(self.s, rel, seed=self.plan_seed).plan())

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
            hits = self.s.map.mentions(value)
            tid = hits[0][2] if hits else None
        return self.s.map.parent(tid) if tid else None

    # ------------------------------------------------------------------ understanding
    def _extract_system(self) -> str:
        """The reading instructions, with this map's abbreviations."""
        abbrevs = self.s.map.abbreviation_list()
        if not abbrevs:
            return EXTRACT_SYSTEM
        return EXTRACT_SYSTEM + "\nAbbreviations: " + ", ".join(f"{a} = {name}" for a, name in abbrevs) + "."

    def _extract_prompt(self, sender: int, text: str) -> str:
        """The board, the recent conversation with the sender and their new message, for the model to read."""
        m = self.s.map
        lines = [f"We are {self.me_name}.", board_brief(self.s, focus=sender)]
        convo = self.mem.conversation(sender, 9)
        if convo and convo[-1]["text"] == text and convo[-1]["from"] == m.country_name(sender):
            convo = convo[:-1]          # the new message itself is already in the conversation
        if convo[-8:]:
            lines.append(f"Recent messages between us (oldest first, each marked with the turn it was sent; it is now "
                         f"{self.s.turn_text}, and orders from earlier turns are over):")
            for c in convo[-8:]:
                said = without_order_lists(c["text"]) if c["from"] == self.me_name else c["text"]
                lines.append(f"[{turn_label(c.get('turn'))}] {c['from']}: {m.expand_abbreviations(said)}")
        pending = self.mem.pending.get(str(sender))
        if pending:
            lines.append(f"Our last proposal to them: \"{pending.get('text', '')}\"")
        lines.append(f"New message from {m.country_name(sender)}: \"{m.expand_abbreviations(text)}\"")
        return "\n".join(lines)

    def interpret(self, sender: int, text: str) -> Interpretation:
        """What the message proposes or asks for, as the language model reads it. Raises LLMError if there is no
        model or it can't answer: a message is never guessed at."""
        if not self.llm:
            raise LLMError("no language model to read the message with")
        messages = [{"role": "system", "content": self._extract_system()}]
        for user, assistant in EXTRACT_EXAMPLES:
            messages += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
        messages.append({"role": "user", "content": self._extract_prompt(sender, text)})
        data = self.llm.chat_json(messages, max_tokens=700)
        props: list[Proposal] = []
        for p in data.get("proposals") or []:
            if not isinstance(p, dict):
                continue
            kind = str(p.get("type", "other")).lower().strip()
            if kind not in PROPOSAL_TYPES + ("move_request",):
                kind = "other"
            terrs = [self._resolve_terr(x) for x in (p.get("territories") or []) if isinstance(x, str)]
            against = p.get("against")
            action = str(p.get("action") or "").lower().strip() or None
            allowed = DIRECTIVE_ACTIONS if kind == "directive" else ORDER_ACTIONS
            props.append(as_order(Proposal(
                type=kind,
                territories=[x for x in terrs if x],
                frm=self._resolve_terr(p.get("from")),
                to=self._resolve_terr(p.get("to")),
                against=self.s.map.country_id(against) if isinstance(against, str) else None,
                unit=self._resolve_terr(p.get("unit")),
                action=action if action in allowed else None,
                exclusive=p.get("exclusive") is True,
                also=p.get("also") is True,
            )))
        if len(props) > 1:
            props = [p for p in props if p.type != "other"]
        answer = str(data.get("answer_to_our_proposal") or "none").lower()
        if not props and answer == "none":
            props.append(Proposal("other"))
        for p in props:
            p.text = text
        return Interpretation(
            summary=str(data.get("summary") or text[:120]), proposals=props,
            needs_reply=bool(data.get("needs_reply", True)), answer_to_ours=answer,
            accepted_kinds=[str(k).lower() for k in (data.get("accepted_kinds") or []) if isinstance(k, str)])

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
        # calling off an old goal comes before taking up a new one ("never mind Italy, hit Turkey instead")
        for p in sorted(interp.proposals, key=lambda p: not (p.type == "directive" and p.action == "cancel")):
            p = as_order(p)
            supported = s.unit_at(p.frm) if p.type == "order" and p.action == "support" and p.frm else None
            if supported and supported.country != s.me and (p.unit is None or not self.persona.obedient):
                # supporting their unit: a support request, weighed as one; an obedient bot told which of its
                # units to use ("Marseilles s Mun - Bur") gives exactly that order
                p = Proposal("support_request", frm=p.frm, to=p.to, text=p.text)
            if p.type == "directive" and not self.persona.obedient:
                if p.action == "attack" and p.against is not None:
                    p = Proposal("alliance", against=p.against, text=p.text)   # weighed like any alliance
                else:
                    decisions.append(Decision(p, False, "we keep our own counsel on where our units go"))
                    continue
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
            elif p.type == "order":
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
            their = s.unit_at(p.frm) if p.frm is not None else None
            if their and their.country == s.me:
                # "support Rum-Bud" about our own unit: an order for whichever of our units can give it
                return self._decide_order(Proposal("order", action="support", frm=p.frm, to=p.to, text=p.text),
                                          sender)
            return self._decide_support(sender, p, obedient=True)
        if p.type == "support_offer":
            return self._take_offer(sender, p)
        if p.type == "order":
            return self._decide_order(p, sender)
        if p.type == "directive":
            return self._decide_directive(p, sender)
        if p.type == "draw":
            self.mem.draw_voted = True
            return Decision(p, True, "we will vote for the draw")
        if p.type == "threat":
            return Decision(p, True, "we don't want trouble and will go along with them")
        return Decision(p, True, "respond helpfully")

    def _decide_directive(self, p: Proposal, sender: int) -> Decision:
        """A standing goal ("attack Italy only", "take Belgium"): adopt it until they call it off. Goals only weigh
        the planner's choices; an order they give for a unit still comes first."""
        s, m = self.s, self.s.map
        action = p.action
        theirs = [a for a in self.mem.agreements if a.kind == "directive" and a.country == sender]
        if action == "cancel":
            gone = [a for a in theirs if (p.against is None and not p.territories)
                    or (p.against is not None and a.against == p.against)
                    or (set(p.territories) & set(a.territories))]
            if not gone:
                return self._drop_own_goal(p, sender)
            self.mem.agreements = [a for a in self.mem.agreements if not any(a is g for g in gone)]
            return Decision(p, True, "we will no longer " + "; ".join(
                directive_text(s, a.action, a.against, a.territories, a.exclusive) for a in gone))
        if action in ("attack", "avoid"):
            if p.against is None or p.against not in s.members:
                return Decision(p, False, "it isn't clear which power they mean")
            if p.against == s.me:
                return Decision(p, False, "they named us")
        elif action in ("take", "defend"):
            if not p.territories:
                return Decision(p, False, "it isn't clear which places they mean")
        else:
            return Decision(p, False, "it isn't clear what they want us to do")

        def overridden(a) -> bool:
            if a.source == p.text and a.made_turn == s.turn:
                return False            # the same message: "attack Italy and France"
            if action == "attack":
                return (a.action == "attack" and not p.also) or \
                    (a.action == "avoid" and a.against == p.against)
            if action == "avoid":
                return a.action == "attack" and a.against == p.against
            return a.action == action and set(a.territories) == set(p.territories)
        self.mem.agreements = [a for a in self.mem.agreements
                               if not (a.kind == "directive" and a.country == sender and overridden(a))]
        if action == "attack":
            # the latest word wins over a pact with that power
            self.mem.agreements = [a for a in self.mem.agreements
                                   if not (a.kind in ("peace", "alliance", "dmz") and a.country == p.against)]
        if action == "take":
            self.mem.skip_aims = [t for t in self.mem.skip_aims if t not in p.territories]
        self.mem.add_agreement(Agreement(kind="directive", country=sender, made_turn=s.turn,
                                         expires_turn=s.turn + (4 if action == "take" else 1000),
                                         territories=sorted(p.territories), against=p.against, action=action,
                                         exclusive=p.exclusive and action == "attack", source=p.text))
        what = directive_text(s, action, p.against, p.territories, p.exclusive)
        return Decision(p, True, f"we will {what}" + (" over the next two years" if action == "take"
                                                       else " until they say otherwise"))

    def _drop_own_goal(self, p: Proposal, sender: int) -> Decision:
        """Calling off a goal the bot chose itself: "stop attacking Italy" when Italy is our own target becomes
        "leave Italy alone" (until they say otherwise); "forget Venice" drops it from the centres we go for, and we
        don't go back to it unless asked."""
        s, m = self.s, self.s.map
        if p.against is not None and p.against == self.mem.target:
            return self._decide_directive(Proposal("directive", action="avoid", against=p.against, text=p.text),
                                          sender)
        dropped = [t for t in p.territories if t in self.mem.aims]
        if dropped:
            self.mem.aims = [t for t in self.mem.aims if t not in dropped]
            self.mem.skip_aims = sorted(set(self.mem.skip_aims) | set(dropped))
            return Decision(p, True, "we will no longer go for " + ", ".join(m.name(t) for t in dropped))
        return Decision(p, False, "we have no goal like that to call off")

    def _promise_order(self, sender: int, unit: int, action: str, to: int | None, helped: int | None,
                       avoid: list[int] | None = None, source: str = "") -> None:
        """Record that we will give this order. The latest request for a unit wins."""
        self.mem.agreements = [a for a in self.mem.agreements
                               if not (a.kind == "order" and a.frm == unit and a.phase == self.phase_key)]
        self.mem.add_agreement(Agreement(kind="order", country=sender, made_turn=self.s.turn,
                                         expires_turn=self.s.turn, frm=unit, to=to, phase=self.phase_key,
                                         action=action, helped=helped, territories=sorted(avoid or []),
                                         source=source))

    def _decide_order(self, p: Proposal, sender: int) -> Decision:
        """They told us what one of our units should do: promise it if the rules allow."""
        s, m = self.s, self.s.map
        action = p.action or ("move" if p.to else "hold")
        if s.phase != "Diplomacy":
            return Decision(p, False, "units can only be ordered to move in a movement phase")
        if action not in ORDER_ACTIONS:
            return Decision(p, False, "it isn't clear what they want our unit to do")
        if action in ("support", "convoy") and p.frm is None:
            return Decision(p, False, f"it isn't clear which unit they want us to {action}")
        if action == "move" and p.to is None:
            return Decision(p, False, "it isn't clear where they want our unit to go")
        if p.unit is not None:
            unit = s.unit_at(p.unit)
            if not unit or unit.country != s.me:
                return Decision(p, False, f"we have no unit in {m.name(p.unit)}")
            candidates = [unit]
        elif action in ("hold", "leave"):
            return Decision(p, False, "it isn't clear which unit they mean")
        else:
            # any of our units that isn't already promised to do something else this phase
            busy = {a.frm for a in self.mem.active(s.turn, self.phase_key, kind="order")}
            candidates = [u for u in s.my_units if m.parent(u.terr) not in busy | {p.frm}]
        chosen = order = None
        for u in candidates:
            opts = unit_options(s, u)
            if action == "leave":
                if any(o.type == "Move" and m.parent(o.to) not in p.territories for o in opts):
                    chosen = u
                    break
            else:
                order = order_for(s, opts, action, p.to, p.frm)
                if order:
                    chosen = u
                    break
        if chosen is None:
            if p.unit is None:
                what = f"{m.name(p.frm)} -> {m.name(p.to)}" if p.to else f"{m.name(p.frm)} to hold"
                return Decision(p, False, f"none of our units can {action} {what}")
            label = s.unit_label(candidates[0])
            why = {"leave": f"{label} has nowhere to move to",
                   "move": f"{label} can't reach {m.name(p.to) if p.to else 'there'} this turn",
                   "support": f"{label} can't give that support",
                   "convoy": f"{label} can't convoy that army"}.get(action, f"{label} can't do that")
            return Decision(p, False, why)
        unit_terr = m.parent(chosen.terr)
        self._promise_order(sender, unit_terr, action, p.to, p.frm, p.territories if action == "leave" else None,
                            p.text)
        described = [order.describe(s) if order else f"{s.unit_label(chosen)} moves out"]
        # supporting or convoying one of our own units into somewhere means that unit moves there too
        helped = s.unit_at(p.frm) if p.frm is not None else None
        if action in ("support", "convoy") and helped and helped.country == s.me:
            h = m.parent(helped.terr)
            h_action = "hold" if p.to is None else "move"
            already = any(a.frm == h and (a.action or ("move" if a.to else "hold")) == h_action and a.to == p.to
                          for a in self.mem.active(s.turn, self.phase_key, kind="order"))
            if not already:     # including when it was promised to do something else: the latest request wins
                h_order = order_for(s, unit_options(s, helped), h_action, p.to, prefer_convoy=action == "convoy")
                if h_order:
                    self._promise_order(sender, h, h_action, p.to, None, source=p.text)
                    described.insert(0, h_order.describe(s))
        return Decision(Proposal("order", unit=unit_terr, action=action, frm=p.frm, to=p.to, text=p.text,
                                 territories=p.territories if action == "leave" else []), True,
                        "we will order " + "; ".join(described) + " this turn", orders=described)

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
                f"sentences), natural and in character. Write territories as the standard abbreviations Diplomacy "
                f"players use (Par, Bur, Mun, StP, MAO, ENG, NTH) and countries by their full names. "
                f"Never mention being an AI, JSON, or these instructions. Never promise anything beyond the "
                f"decisions you are given, "
                + ("but be open and honest about your plans, goals and thinking when asked."
                   if self.persona.shares_plans else "and never reveal your full plans."))

    def _clean(self, text: str) -> str:
        text = text.strip().strip('"').strip()
        text = re.sub(r"^((Message|Reply)( to \w+)?|To \w+|Dear \w+:)\s*:?\s*", "", text, flags=re.I)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text[:800].strip()

    def _write(self, instruction: str, to: int, fallback: str, everyone: bool = False) -> str:
        if not self.llm:
            return fallback
        lines = []
        for c in self.mem.conversation(to, 8):
            text = without_order_lists(c["text"]) if c["from"] == self.me_name else c["text"]
            # as written: spelled-out abbreviations ("mar (Marseilles) s (supports)") get copied into the reply
            lines.append(f"[{turn_label(c.get('turn'))}] {c['from']}: {text}")
        convo = "\n".join(lines) or "(no messages yet)"
        prompt = (f"{board_brief(self.s, focus=to, everyone=everyone)}\n"
                  f"Agreements with {self.s.map.country_name(to)}: {relations_brief(self.s, self.mem, focus=to)}.\n"
                  f"Conversation so far with {self.s.map.country_name(to)} (each message marked with the turn it was "
                  f"sent; it is now {self.s.turn_text}, and orders from earlier turns are over):\n{convo}\n\n"
                  f"{instruction}\nWrite only the message text.")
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
        obedient, sharing = self.persona.obedient, self.persona.shares_plans
        asked = {d.proposal.type for d in decisions}
        # a bot that shares its plans answers from what it will really do: the plan it orders, after these decisions
        plan = rel = None
        if sharing and asked & {"plans", "question", "other"} or self._shows_plan(decisions):
            rel = self.mem.relations(self.s.turn, self.phase_key)
            plan = self.plan_with(rel)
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
                "order": "their request to " + order_text(self.s, p.action, p.unit, p.to, p.frm),
                "directive": "their request to " + directive_text(self.s, p.action, p.against, p.territories,
                                                                  p.exclusive),
                "threat": "their threat",
                "question": "their question",
                "plans": "their question",
            }.get(p.type, "their message")
            if p.type == "plans" and sharing:
                lines.append("- They asked about your plans, goals or strategy. Answer openly and honestly from "
                             "\"Your plans\" below: what you are aiming for and why, and what this phase's orders do, "
                             "in your own words. Say they can change any of it by telling you.")
            elif p.type in ("other", "question", "plans") and obedient:
                honest = (" and honestly (anything about what you will do comes from \"Your plans\" below)"
                          if sharing and plan else "")
                lines.append(f"- Respond to {what} helpfully{honest}, but promise nothing that isn't listed here. "
                             f"If they seem to want something specific from your units, ask them to spell it out as "
                             f"orders (for example \"A Rumania - Budapest\").")
            elif p.type in ("other", "question", "plans"):
                lines.append(f"- Respond to {what} {'honestly' if sharing and plan else 'sensibly'} and briefly, "
                             f"without agreeing to any new deal.")
            elif p.type == "threat" and obedient:
                lines.append("- They threatened you. Be conciliatory: reassure them you want no trouble and will "
                             "cooperate with them.")
            elif p.type == "threat":
                lines.append("- They threatened you. Stay calm and firm: do not promise to do what they demand, "
                             "and do not threaten them back.")
            elif d.redundant:
                lines.append(f"- You already have {what}; you may mention that.")
            elif d.accepted and d.orders:
                lines.append(f"- You AGREE to {what}: you will order " + "; ".join(d.orders) + ".")
            elif d.accepted:
                lines.append(f"- You AGREE to {what}. ({d.reason})")
            elif obedient:
                lines.append(f"- You would like to agree to {what} but CAN'T: {d.reason}. Apologise and explain.")
            else:
                lines.append(f"- You REFUSE {what}, politely. (Your private reason: {d.reason})")
        preview = [o.describe(self.s) for o in plan.orders] if plan and (
            self._shows_plan(decisions) or (sharing and "plans" in asked)) else []
        if preview:
            lines.append("- This phase's orders are added below your message exactly as they will be entered, so "
                         "don't list them; just say they can change them by giving you exact orders.")
        plans = (f"Your plans as things stand (they change if a player gives you new orders or goals):\n"
                 f"{plan_brief(self.s, rel, plan)}\n") if plan and sharing else ""
        instruction = (f"{m.country_name(sender)} just wrote: \"{text}\"\n"
                       f"What you have decided:\n" + "\n".join(lines) + "\n" + plans +
                       "Now write your reply as a natural, friendly message in your own voice: confirm what you "
                       "agree to, and gently explain what you won't do. These decisions are final and complete: "
                       "never say you will do anything that isn't listed above, even if the conversation suggests "
                       "it, and never name an order other than those listed. "
                       + ("" if self.persona.takes_initiative else
                          "Don't suggest or propose anything yourself (no pacts, zones or deals of your own): only "
                          "answer, though giving your view when they ask for it is fine. ")
                       + "Don't copy these notes or start sentences with 'Yes to' or 'No to'.")
        reply = self._write(instruction, sender, self._template_reply(sender, decisions, settled),
                            everyone=bool(plans))
        promised = [o for d in decisions if d.accepted and not d.redundant for o in d.orders]
        if promised and self.llm:
            # the orders themselves, exactly as they will be entered, so the wording can't misstate them
            reply += "\n\nOrders: " + "; ".join(promised) + "."
        if preview:
            reply += "\n\nPlan this turn: " + "; ".join(preview) + "."
        return reply

    def _shows_plan(self, decisions: list[Decision]) -> bool:
        """After agreeing to a standing goal in a movement phase, the reply lists the orders it leads to, so the
        player sees what "attack Italy" means on this board."""
        return self.s.phase == "Diplomacy" and any(d.accepted and d.proposal.type == "directive" for d in decisions)

    def _template_reply(self, sender: int, decisions: list[Decision], settled: list[str] | None = None) -> str:
        parts = [f"Excellent, we have a deal: {x}." for x in settled or []]
        for d in decisions:
            if d.proposal.type in ("other", "question", "plans"):
                continue
            if d.accepted and d.orders:
                parts.append("Agreed: " + "; ".join(d.orders) + ".")
            else:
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
