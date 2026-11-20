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
from .strategy import ORDER_ACTIONS, Plan, Planner, Relations, order_for

log = logging.getLogger(__name__)

PROPOSAL_TYPES = ("peace", "alliance", "dmz", "support_request", "support_offer", "order", "directive", "draw",
                  "question", "threat", "other")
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
def turn_label(turn: int | None) -> str:
    """A game turn number as players say it: 0 is "Spring 1901", 3 is "Autumn 1902"."""
    if turn is None or turn < 0:
        return "earlier"
    return f"{'Spring' if turn % 2 == 0 else 'Autumn'} {1901 + turn // 2}"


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
 "proposals": [{"type": "<type>", "unit": "<territory>", "action": "<action>", "from": "<territory>", "to": "<territory>", "territories": ["<territory>", ...], "against": "<country>", "exclusive": true or false}]}
Types:
- "order": they tell us what one of OUR units should do. "unit" is always one of the units listed under "Your units",
  never the sender's or anyone else's; "hold everything" or "all of them" means every one of our units. One proposal per unit.
  An order written out for one of our units ("F StP(sc) - Bot" when we have a fleet in St. Petersburg) is a request
  that we give it, even with no other words around it.
  "unit" = where our unit is. "action" is one of:
    "move": "to" = where it goes
    "hold": it stays where it is
    "leave": it moves out of where it is, anywhere ("move out of Denmark", "get out of there")
    "support": "from" = where the supported unit is (ours or anyone's), "to" = where that unit moves (leave "to" empty for a support to hold)
    "convoy": "from" = where the convoyed army is, "to" = its destination
  If they don't say which of our units should give a support or convoy, leave "unit" empty.
- "directive": a general goal for our units rather than an order for one unit. "action" is one of:
    "attack": go after a power ("against" = the power): "attack Italy", "go after Italy", "target Italy", "hit Italy",
      "move on Italy", "war on Italy". "exclusive": true only if they want that power and nobody else: "only Italy",
      "focus on Italy", "concentrate on Italy", "everything against Italy"; otherwise false ("go after Italy")
    "avoid": leave a power alone ("against" = the power): "leave Germany alone", "don't attack Germany"
    "take": capture places ("territories")
    "defend": hold on to places ("territories")
    "cancel": call off an earlier goal ("against" or "territories" say which; leave both empty for all of them)
- "support_request": they ask us to support THEIR OWN unit without saying which of our units should. "from" = their unit, "to" = where it moves (empty for a hold)
- "support_offer": they offer that THEY will support OUR unit. "from" = our unit, "to" = where it moves
- "peace": non-aggression, ceasefire, truce, promise not to attack each other
- "alliance": working together, usually against a common enemy (put the enemy in "against")
- "dmz": keep a territory empty / neither side moves into it / "stay out of X" (list it in "territories")
- "draw": they propose ending the game in a draw
- "question": they ask a question that should be answered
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
     'Belgium? I won\'t attack you."',
     '{"summary": "Germany wants Burgundy demilitarised, French support for Ruhr to Belgium, and peace.", '
     '"needs_reply": true, "answer_to_our_proposal": "none", "proposals": [{"type": "dmz", "territories": '
     '["Burgundy"]}, {"type": "support_request", "from": "Ruhr", "to": "Belgium"}, {"type": "peace"}]}'),
    ('We are Italy.\nYour units: A Rumania, A Trieste, F Naples, F Greece.\nRussia\'s units: A Galicia, F Sevastopol.\n'
     'Recent messages between us (oldest first):\nRussia: get out of the balkans\n'
     'Italy: Happy to help, but which units do you mean?\n'
     'New message from Russia: "all of them. and rum (Rumania)-bud (Budapest), use tri (Trieste) to support it"',
     '{"summary": "Russia wants our Balkan units out, and Rumania to Budapest supported by Trieste.", '
     '"needs_reply": true, "answer_to_our_proposal": "none", "proposals": [{"type": "order", "unit": "Greece", '
     '"action": "leave"}, {"type": "order", "unit": "Rumania", "action": "move", "to": "Budapest"}, {"type": "order", '
     '"unit": "Trieste", "action": "support", "from": "Rumania", "to": "Budapest"}]}'),
    ('We are Austria.\nYour units: A Trieste, A Vienna, F Smyrna.\nItaly\'s units: A Venice, F Naples.\n'
     'New message from Russia: "attack italy only, and take ven (Venice)"',
     '{"summary": "Russia wants us to attack Italy and nobody else, and to take Venice.", "needs_reply": true, '
     '"answer_to_our_proposal": "none", "proposals": [{"type": "directive", "action": "attack", "against": "Italy", '
     '"exclusive": true}, {"type": "directive", "action": "take", "territories": ["Venice"]}]}'),
]

# what may stand between the two territories of a move: "Mun-Bur", "Mun - Bur", "Mun -> Bur", "Mun to Bur"
_MOVE_GAP = re.compile(r"\s*(?:-+>?|–|—|→|=>|>|\bto\b|\binto\b|\bmoves? to\b)\s*", re.I)
_SUPPORT = re.compile(r"\bsupport(?:s|ing)?\b|(?<![\w'])s(?![\w'])", re.I)
_CONVOY = re.compile(r"\bconvoy(?:s|ing)?\b|(?<![\w'])c(?![\w'])", re.I)
_HOLD = re.compile(r"\bhold(?:s|ing)?\b|(?<![\w'])h(?![\w'])", re.I)
_LEAVE = re.compile(r"\b(?:(?:move|get|pull|go|clear)\s+out(?:\s+of)?|leave|vacate|evacuate|withdraw(?:\s+from)?)\b",
                    re.I)
_WITH = re.compile(r"\b(?:with|using|from|by)\b", re.I)
_NEGATION = re.compile(r"\b(?:don'?t|do not|never|won'?t|not|nor)\b", re.I)
_OFFER = re.compile(r"\b(?:i|we)(?:'ll| will| can| could| am going to| are going to| shall)\s+support", re.I)
_DMZ = re.compile(r"\b(?:dmz|demilitari[sz]ed?|stay out of|keep out of|stay away from|keep away from|keep .* empty|"
                  r"leave .* empty|(?:don'?t|do not|not|won'?t|never) (?:move|go|sail|march|come|enter)(?: (?:in)?to)?)\b",
                  re.I)
# words that point at our units without naming where they are: "all of them", "the rest hold", "your fleet"
_COLLECTIVE = re.compile(r"\b(?:all|every\w*|each|rest|others?|them|those|these|units?|arm(?:y|ies)|fleets?)\b", re.I)
# a sentence ends at . ? ! (but not the dot in "St. Petersburg"); clauses at , ; "and" "then" "also"
_SPLIT = re.compile(r"[,;\n?!]|(?<![Ss]t)\.(?=\s|$)|\band\b|\bthen\b|\balso\b|\bplus\b", re.I)
REGIONS = {
    "balkans": ["Serbia", "Bulgaria", "Rumania", "Greece", "Albania"],
    "scandinavia": ["Norway", "Sweden", "Denmark", "Finland"],
    "low countries": ["Holland", "Belgium"],
    "iberia": ["Spain", "Portugal"],
}


def _find_terrs(state: GameState, text: str) -> list[int]:
    """Every territory name or abbreviation mentioned in the text, in order of appearance."""
    return [tid for _, _, tid, _ in state.map.mentions(text)]


def parse_orders(state: GameState, text: str) -> list[Proposal]:
    """Orders written out in the message, read without a language model: "rum-bud", "move Paris to Picardy",
    "support rum-bud with tri", "hold bla", "move out of Denmark", "nth convoys lon-bel".

    Returns "order" proposals for our own units, "support_request" for a support of someone else's unit that
    doesn't say which of ours should give it, and "support_offer" for "I will support ...". Anything about a unit
    that isn't ours (other than a support) is left alone: "I'll move Mun-Bur" is their plan, not a request."""
    m = state.map

    def ours(t: int | None) -> bool:
        u = state.unit_at(t) if t is not None else None
        return bool(u and u.country == state.me)

    props: list[Proposal] = []
    carry = None                    # "hold bur and par": the action carries over to a bare list of our units
    for seg in _SPLIT.split(text):
        if not seg or not seg.strip():
            continue
        if _NEGATION.search(seg) or _DMZ.search(seg):
            carry = None
            continue
        hits = m.mentions(seg)
        terrs = [m.parent(tid) for _, _, tid, _ in hits]
        pairs = [(i, i + 1) for i in range(len(hits) - 1)
                 if _MOVE_GAP.fullmatch(seg[hits[i][1]:hits[i + 1][0]])]
        regions = [m.parent(t) for name, members in REGIONS.items() if re.search(rf"\b{name}\b", seg, re.I)
                   for t in (m.find(x) for x in members) if t is not None]
        sup, conv = _SUPPORT.search(seg), _CONVOY.search(seg)
        if (sup or conv) and terrs:
            kw = sup or conv
            action = "support" if sup else "convoy"
            if pairs:
                i, j = pairs[0]
                helped, to = terrs[i], terrs[j]
                others = [t for k, t in enumerate(terrs) if k not in (i, j)]
            else:
                if action == "convoy":
                    continue
                helped, to = None, None
                w = _WITH.search(seg, kw.end())
                before = [t for (st, _, _, _), t in zip(hits, terrs) if st < kw.start()]
                after = [t for (st, _, _, _), t in zip(hits, terrs) if st > kw.end() and (not w or st < w.start())]
                later = [t for (st, _, _, _), t in zip(hits, terrs) if w and st > w.end()]
                helped = after[0] if after else None
                others = before + later
                if helped is None:
                    continue
            supporter = next((t for t in others if ours(t)), None)
            if supporter is not None:
                props.append(Proposal("order", unit=supporter, action=action, frm=helped, to=to))
            elif _OFFER.search(seg) and action == "support":
                props.append(Proposal("support_offer", frm=helped, to=to))
            elif ours(helped):
                props.append(Proposal("order", unit=None, action=action, frm=helped, to=to))
            elif action == "support":
                props.append(Proposal("support_request", frm=helped, to=to))
            carry = None
            continue
        leave = _LEAVE.search(seg)
        if leave:
            targets = [t for (st, _, _, _), t in zip(hits, terrs) if st > leave.start()] + regions
            props += [Proposal("order", unit=t, action="leave", territories=sorted(set(regions)) if t in regions else [])
                      for t in dict.fromkeys(targets) if ours(t)]
            carry = "leave"
            continue
        if pairs:
            props += [Proposal("order", unit=terrs[i], action="move", to=terrs[j]) for i, j in pairs if ours(terrs[i])]
            carry = None
            continue
        action = "hold" if _HOLD.search(seg) else carry
        if action:
            props += [Proposal("order", unit=t, action=action) for t in dict.fromkeys(terrs + regions) if ours(t)]
            carry = action
    return props


_ATTACK = re.compile(r"\b(?:attack(?:ing)?|go(?:ing)? after|move against|moving against|turn on|invade|stab|"
                     r"declare war on|war (?:on|with|against)|fight)\s+(?:only\s+|just\s+)?(?:the\s+)?([A-Za-z]+)",
                     re.I)
_AVOID = re.compile(r"\b(?:leave|spare|stay away from|make peace with)\s+(?:the\s+)?([A-Za-z]+)", re.I)
_ONLY = re.compile(r"\bonly\b|\bjust\b|\b(?:nobody|no one|noone|anyone|anybody) else\b|"
                   r"\bleave (?:everyone|everybody|the rest|the others)(?: else)? alone\b", re.I)
_TOO = re.compile(r"\b(?:too|also|as well)\b", re.I)
_TAKE = re.compile(r"\b(?:take|capture|grab|seize|conquer)\b", re.I)
_DEFEND = re.compile(r"\b(?:defend|protect|guard|hold on to|hold onto)\b", re.I)
_CANCEL = re.compile(r"\b(?:cancel|call off|forget (?:it|that|about)|never ?mind|scrap that)\b", re.I)


def parse_directives(state: GameState, text: str) -> list[Proposal]:
    """Standing goals in plain words, read without a language model: "attack Italy only", "don't attack Austria",
    "stop attacking Italy", "take Belgium", "defend Munich", "forget that"."""
    m = state.map
    props: list[Proposal] = []
    exclusive = bool(_ONLY.search(text))
    for mm in _ATTACK.finditer(text):
        before = text[:mm.start()]
        if re.search(r"\b(?:i|we)(?:'ll| will|'m going to| am going to| are going to| shall| plan to)\s*$",
                     before, re.I):
            continue                    # their own plan, not something they ask of us
        # "attack Italy and Germany", "attack Italy, France or Turkey"
        names, rest = [mm.group(1)], text[mm.end():]
        while (more := re.match(r"\s*(?:,|\band\b|&|\bor\b)\s*(?:the\s+)?([A-Za-z]+)", rest, re.I)) and \
                m.country_id(more.group(1)):
            names.append(more.group(1))
            rest = rest[more.end():]
        for name in names:
            cid = m.country_id(name)
            if not cid or cid == state.me:
                continue
            if re.search(r"\b(?:stop|quit|no more)\s*$", before, re.I):
                props.append(Proposal("directive", action="cancel", against=cid))
            elif re.search(r"(?:\bdon'?t|\bdo not|\bnever|\bnot)\s*$", before, re.I):
                props.append(Proposal("directive", action="avoid", against=cid))
            else:
                props.append(Proposal("directive", action="attack", against=cid, exclusive=exclusive))
    for mm in _AVOID.finditer(text):
        cid = m.country_id(mm.group(1))
        if cid and cid != state.me and not any(p.against == cid for p in props):
            props.append(Proposal("directive", action="avoid", against=cid))
    for seg in _SPLIT.split(text):
        if not seg or not seg.strip() or _NEGATION.search(seg):
            continue
        for rx, action in ((_TAKE, "take"), (_DEFEND, "defend")):
            kw = rx.search(seg)
            if kw:
                places = [m.parent(tid) for st, _, tid, _ in m.mentions(seg) if st > kw.start()]
                if places:
                    props.append(Proposal("directive", action=action, territories=sorted(set(places))))
    if _CANCEL.search(text) and not any(p.action == "cancel" for p in props):
        cid = next((m.country_id(w) for w in re.findall(r"[A-Za-z]+", text) if m.country_id(w)), None)
        places = sorted({m.parent(t) for t in _find_terrs(state, text)}) if cid is None else []
        props.append(Proposal("directive", action="cancel", against=cid, territories=places))
    return props


def regex_interpret(state: GameState, text: str) -> list[Proposal]:
    """Keyword fallback for when the model is unavailable or misses something explicit."""
    m = state.map
    t = text.lower()
    props = parse_orders(state, text) + parse_directives(state, text)
    if re.search(r"\b(peace|non[- ]?aggression|ceasefire|cease-fire|truce|won'?t attack|not attack|friends)\b", t):
        props.append(Proposal("peace"))
    if re.search(r"\b(alliance|ally|allies|allied|team up|work together|join forces)\b", t):
        against = None
        mm = re.search(r"against\s+([a-z]+)", t)
        if mm:
            against = m.country_id(mm.group(1))
        props.append(Proposal("alliance", against=against))
    if _DMZ.search(t):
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
                 rng: random.Random | None = None, plan_seed: int | None = None,
                 plan_with: Callable[[Relations], Plan] | None = None, keyword_reader: bool = True):
        self.llm = llm
        # Read messages with keywords as well as the model: written orders ("rum-bud") and goals ("attack Italy")
        # override the model's reading, keywords add deals it missed and stand in for it when it is down. Off: the
        # model's reading is the only one, and a message it can't read is an error (LLMError), not a guess.
        self.keyword_reader = keyword_reader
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
            hits = _find_terrs(self.s, value)
            tid = hits[0] if hits else None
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
            lines.append("Recent messages between us (oldest first):")
            lines += [f"{c['from']}: {m.expand_abbreviations(c['text'])}" for c in convo[-8:]]
        pending = self.mem.pending.get(str(sender))
        if pending:
            lines.append(f"Our last proposal to them: \"{pending.get('text', '')}\"")
        lines.append(f"New message from {m.country_name(sender)}: \"{m.expand_abbreviations(text)}\"")
        return "\n".join(lines)

    def interpret(self, sender: int, text: str) -> Interpretation:
        props: list[Proposal] = []
        summary = text[:120]
        needs_reply = True
        answer = "none"
        accepted_kinds: list[str] = []
        pending = self.mem.pending.get(str(sender))
        if not self.llm and not self.keyword_reader:
            raise LLMError("no language model to read the message with, and the keyword reader is off")
        if self.llm:
            messages = [{"role": "system", "content": self._extract_system()}]
            for user, assistant in EXTRACT_EXAMPLES:
                messages += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
            messages.append({"role": "user", "content": self._extract_prompt(sender, text)})
            try:
                data = self.llm.chat_json(messages, max_tokens=700)
                summary = str(data.get("summary") or summary)
                needs_reply = bool(data.get("needs_reply", True))
                answer = str(data.get("answer_to_our_proposal") or "none").lower()
                accepted_kinds = [str(k).lower() for k in (data.get("accepted_kinds") or []) if isinstance(k, str)]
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
                        # a small model reads "only" into "leave my stuff alone": the words must say it
                        exclusive=p.get("exclusive") is True and (not self.keyword_reader
                                                                  or bool(_ONLY.search(text))),
                    )))
            except LLMError as exc:
                if not self.keyword_reader:
                    raise
                log.warning("Could not interpret message with the model: %s", exc)
        # A model order must be about something the message mentions: a small model turns "don't go to eng" into
        # "everything holds". Orders are kept for units the message names (or names the region of), refers to as a
        # group ("all of them", "the rest"), or whose destination it names ("go to Burgundy").
        m = self.s.map
        mentioned = {m.parent(t) for t in _find_terrs(self.s, text)}
        mentioned |= {m.parent(t) for name, members in REGIONS.items() if re.search(rf"\b{name}\b", text, re.I)
                      for t in (m.find(x) for x in members) if t is not None}
        keep_out = mentioned if _DMZ.search(text) else set()
        collective = bool(_COLLECTIVE.search(text))

        def about_this_message(p: Proposal) -> bool:
            if p.type != "order" or p.unit is None:
                return True
            if p.to is not None and p.to in keep_out:
                return False            # "don't go to eng" read backwards as a move there
            return collective or bool({p.unit, p.frm, p.to} & mentioned)

        dropped = [p for p in props if not about_this_message(p)]
        if dropped:
            log.info("Ignoring the model's orders the message doesn't ask for: %s",
                     "; ".join(f"{p.action} {m.name(p.unit)}" for p in dropped))
            props = [p for p in props if about_this_message(p)]
        written: list[Proposal] = []
        if self.keyword_reader:
            # Orders written out in the text are read exactly, and beat the model's reading of them (a small model
            # turns "swe-fin, nwy-nth" into demilitarised zones). Keywords also cover a missing model, or a model that
            # summarised the message but returned no proposals.
            written = parse_orders(self.s, text)
            if written:
                dmz_words = bool(_DMZ.search(text))
                mentioned = {self.s.map.parent(t) for t in _find_terrs(self.s, text)}
                covered = {p.unit for p in written} | {p.frm for p in written} | mentioned
                # the model's orders for units the written ones don't mention ("rum-bud, the rest hold") still count
                props = [p for p in props if (p.type == "order" and p.unit is not None and p.unit not in covered)
                         or (p.type not in ("order", "support_request", "support_offer")
                             and (p.type != "dmz" or dmz_words))] + written
            # goals in plain words ("attack Italy only"): a small model reads these as threats
            for d in parse_directives(self.s, text):
                props = [p for p in props if p.type != "threat"]
                same = next((p for p in props if p.type == "directive" and p.action == d.action
                             and p.against == d.against and set(p.territories) == set(d.territories)), None)
                if same:
                    same.exclusive |= d.exclusive
                else:
                    props.append(d)
            model_found_nothing = all(p.type in ("other", "question") for p in props)
            for rp in regex_interpret(self.s, text):
                if rp.type in ("order", "support_request", "support_offer", "directive"):
                    continue                # already handled above
                if not any(p.type == rp.type for p in props):
                    if self.llm is None or model_found_nothing or rp.type in ("peace", "alliance", "dmz", "draw"):
                        props.append(rp)
        if len(props) > 1:
            props = [p for p in props if p.type != "other"]
        if self.keyword_reader:
            answer, accepted_kinds = self._keyword_answer(text, pending, bool(written), answer, accepted_kinds)
        if not props and answer == "none":
            props.append(Proposal("other"))
        for p in props:
            p.text = text
        return Interpretation(summary=summary, proposals=props, needs_reply=needs_reply, answer_to_ours=answer,
                              accepted_kinds=accepted_kinds)

    @staticmethod
    def _keyword_answer(text: str, pending, written: bool, answer: str,
                        accepted_kinds: list[str]) -> tuple[str, list[str]]:
        """Second-guess the model's reading of their answer to our proposal with yes/no words."""
        t = text.lower()
        yes = re.search(r"\b(yes|agreed|agree|deal|sounds good|sure|accept|happy to|of course|ok(ay)?)\b", t)
        no = re.search(r"\b(no|not|decline|refuse|reject|can'?t|won'?t|however|but)\b", t)
        if written and answer in ("accept", "partial") and not yes:
            answer = "none"         # a message of orders isn't an answer to what we proposed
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
        return answer, accepted_kinds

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
                return Decision(p, False, "they have no standing instruction like that to call off")
            self.mem.agreements = [a for a in self.mem.agreements if not any(a is g for g in gone)]
            if self.mem.target in {a.against for a in gone if a.action == "attack"}:
                self.mem.target = None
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
                return (a.action == "attack" and not _TOO.search(p.text)) or \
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
            self.mem.target = p.against
        self.mem.add_agreement(Agreement(kind="directive", country=sender, made_turn=s.turn,
                                         expires_turn=s.turn + (4 if action == "take" else 1000),
                                         territories=sorted(p.territories), against=p.against, action=action,
                                         exclusive=p.exclusive and action == "attack", source=p.text))
        what = directive_text(s, action, p.against, p.territories, p.exclusive)
        return Decision(p, True, f"we will {what}" + (" over the next two years" if action == "take"
                                                       else " until they say otherwise"))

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
        lines = []
        for c in self.mem.conversation(to, 8):
            text = c["text"]
            if c["from"] == self.me_name:
                # the orders listed under our earlier replies belong to their turn; left in, the model repeats them
                text = re.split(r"\n\n(?:Orders|Plan this turn): ", text)[0]
            lines.append(f"[{turn_label(c.get('turn'))}] {c['from']}: {self.s.map.expand_abbreviations(text)}")
        convo = "\n".join(lines) or "(no messages yet)"
        prompt = (f"{board_brief(self.s, focus=to)}\n"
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
            }.get(p.type, "their message")
            obedient = self.persona.obedient
            if p.type in ("other", "question"):
                lines.append(f"- Respond to {what} helpfully, but promise nothing that isn't listed here. If they "
                             f"seem to want something specific from your units, ask them to spell it out as orders "
                             f"(for example \"A Rumania - Budapest\")." if obedient else
                             f"- Respond to {what} sensibly and briefly, without agreeing to any new deal.")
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
        preview = self._plan_preview(decisions)
        if preview:
            lines.append("- The orders this means for this turn are added below your message, so don't list "
                         "them; just say they can change them by giving you exact orders.")
        instruction = (f"{m.country_name(sender)} just wrote: \"{m.expand_abbreviations(text)}\"\n"
                       f"What you have decided:\n" + "\n".join(lines) + "\n"
                       "Now write your reply as a natural, friendly message in your own voice: confirm what you "
                       "agree to, and gently explain what you won't do. These decisions are final and complete: "
                       "never say you will do anything that isn't listed above, even if the conversation suggests "
                       "it, and never name an order other than those listed. "
                       + ("" if self.persona.takes_initiative else
                          "Don't suggest or propose anything yourself (no pacts, zones or deals of your own): only answer. ")
                       + "Don't copy these notes or start sentences with 'Yes to' or 'No to'.")
        reply = self._write(instruction, sender, self._template_reply(sender, decisions, settled))
        promised = [o for d in decisions if d.accepted and not d.redundant for o in d.orders]
        if promised and self.llm:
            # the orders themselves, exactly as they will be entered, so the wording can't misstate them
            reply += "\n\nOrders: " + "; ".join(promised) + "."
        if preview:
            reply += "\n\nPlan this turn: " + "; ".join(preview) + "."
        return reply

    def _plan_preview(self, decisions: list[Decision]) -> list[str]:
        """After agreeing to a standing goal in a movement phase, the orders it leads to, so the player sees what
        "attack Italy" means on this board."""
        if self.s.phase != "Diplomacy" or not any(d.accepted and d.proposal.type == "directive" for d in decisions):
            return []
        plan = self.plan_with(self.mem.relations(self.s.turn, self.phase_key))
        return [o.describe(self.s) for o in plan.orders]

    def _template_reply(self, sender: int, decisions: list[Decision], settled: list[str] | None = None) -> str:
        parts = [f"Excellent, we have a deal: {x}." for x in settled or []]
        for d in decisions:
            if d.proposal.type in ("other", "question"):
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
