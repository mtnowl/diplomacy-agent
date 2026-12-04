"""How well the language model reads terse Diplomacy messages: abbreviations and order notation.

Runs each message through the bot's reader against the configured model and scores it against the expected
reading. Run it where the model is reachable, e.g. in the bots container:

    docker compose exec -T bots python tools/eval_reading.py [--runs 3] [--jobs 4] [--only SUBSTRING] [-v]

Only orders (supports included), keep-out (dmz) proposals, standing goals and questions about our plans are scored;
peace, other questions and the like are ignored.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
try:
    import pytest  # noqa: F401  (the test helpers import it; the bots container doesn't have it)
except ImportError:
    import types
    sys.modules["pytest"] = types.SimpleNamespace(fixture=lambda *a, **k: (lambda f: f))

from conftest import COUNTRIES, make_state  # noqa: E402
import json  # noqa: E402

from diplobot.config import Config  # noqa: E402
from diplobot.llm import LLMError, describe, make_llm  # noqa: E402
from diplobot.mapdata import GameMap  # noqa: E402
from diplobot.memory import GameMemory  # noqa: E402
from diplobot.press import Negotiator  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
START = None        # the S1901 board
FRANCE_MID = [("France", "Fleet", "English Channel"), ("France", "Army", "Picardy"), ("France", "Army", "Burgundy"),
              ("France", "Fleet", "Mid-Atlantic Ocean"), ("England", "Fleet", "North Sea"),
              ("England", "Army", "Wales"), ("Germany", "Army", "Ruhr"), ("Germany", "Army", "Munich")]
RUSSIA_START = None
# Autumn 1901 (the board, then the turn): the game where an old turn's orders were read into a new message
FRANCE_A1901 = ([("France", "Fleet", "Mid-Atlantic Ocean"), ("France", "Army", "Burgundy"),
                 ("France", "Army", "Marseilles"), ("England", "Fleet", "Norwegian Sea"),
                 ("England", "Army", "Yorkshire"), ("England", "Fleet", "North Sea")], 1)
SPRING_1901 = [("England", "F Bre–MAO, A Par–Bur, A Mar S A Par–Bur", 0),
               ("France", "Got it, England! F Bre -> MAO, A Par -> Bur, and A Mar supports Par -> Bur. Things are "
                          "shaping up nicely together. Let's keep the momentum!\n\nOrders: F Bre -> MAO; A Par -> Bur; "
                          "A Mar supports Par -> Bur.", 0)]
ITALY_MID = [("Italy", "Fleet", "Ionian Sea"), ("Italy", "Army", "Apulia"), ("Italy", "Army", "Venice"),
             ("Italy", "Fleet", "Tyrrhenian Sea"), ("Austria", "Army", "Trieste"), ("Austria", "Army", "Serbia"),
             ("Turkey", "Fleet", "Aegean Sea"), ("Turkey", "Army", "Bulgaria")]

# (we are, sender, board, message, expected readings[, readings that may also appear])
# a reading: ("order", unit, action, from, to) | ("dmz", territory, ...) |
#            ("directive", action, power, exclusive, territory, ...) | ("plans",)
CASES = [
    ("France", "England", START, "don't go to eng", [("dmz", "English Channel")]),
    ("France", "England", START, "stay out of the channel", [("dmz", "English Channel")]),
    ("France", "Germany", START, "keep out of bur and bel", [("dmz", "Belgium", "Burgundy")]),
    ("France", "England", START, "bre-mao", [("order", "Brest", "move", None, "Mid-Atlantic Ocean")]),
    ("France", "England", START, "F Bre - Eng", [("order", "Brest", "move", None, "English Channel")]),
    ("France", "England", START, "par h", [("order", "Paris", "hold", None, None)]),
    ("France", "Italy", START, "A Mar -> Spa", [("order", "Marseilles", "move", None, "Spain")]),
    ("France", "England", START, "bre to pic, par to gas, mar h", [
        ("order", "Brest", "move", None, "Picardy"), ("order", "Paris", "move", None, "Gascony"),
        ("order", "Marseilles", "hold", None, None)]),
    ("France", "England", START, "A Par - Bur, A Mar S A Par - Bur", [
        ("order", "Paris", "move", None, "Burgundy"), ("order", "Marseilles", "support", "Paris", "Burgundy")]),
    ("France", "England", START, "mar s par-bur", [("order", "Marseilles", "support", "Paris", "Burgundy")]),
    ("France", "England", START, "A Par S A Mar", [("order", "Paris", "support", "Marseilles", None)]),
    ("France", "Germany", START, "mar s mun-bur", [("order", "Marseilles", "support", "Munich", "Burgundy")]),
    ("France", "Germany", START, "pls support mun-bur", [("order", None, "support", "Munich", "Burgundy")]),
    ("France", "England", START, "hold everything", [
        ("order", "Brest", "hold", None, None), ("order", "Paris", "hold", None, None),
        ("order", "Marseilles", "hold", None, None)]),
    ("France", "England", FRANCE_MID, "eng c pic-lon", [("order", "English Channel", "convoy", "Picardy", "London")],
     [("order", "Picardy", "move", None, "London")]),
    ("France", "England", FRANCE_MID, "F ENG C A PIC - BEL, A BUR S A PIC - BEL", [
        ("order", "English Channel", "convoy", "Picardy", "Belgium"),
        ("order", "Burgundy", "support", "Picardy", "Belgium")],
     [("order", "Picardy", "move", None, "Belgium")]),     # the convoyed army is ours, so its move is implied
    ("France", "England", FRANCE_MID, "A Pic - Bel via convoy", [("order", "Picardy", "move", None, "Belgium")]),
    ("France", "England", FRANCE_MID, "mao-wes, bur s ruh-bel", [
        ("order", "Mid-Atlantic Ocean", "move", None, "Western Mediterranean"),
        ("order", "Burgundy", "support", "Ruhr", "Belgium")]),
    ("France", "England", FRANCE_MID, "eng s nth-bel", [("order", "English Channel", "support", "North Sea", "Belgium")]),
    ("Russia", "England", RUSSIA_START, "F StP(sc) - Bot", [("order", "St. Petersburg", "move", None, "Gulf of Bothnia")]),
    ("Russia", "Turkey", RUSSIA_START, "sev-rum, war-gal, mos-ukr", [
        ("order", "Sevastopol", "move", None, "Rumania"), ("order", "Warsaw", "move", None, "Galicia"),
        ("order", "Moscow", "move", None, "Ukraine")]),
    ("Russia", "Turkey", RUSSIA_START, "dmz bla", [("dmz", "Black Sea")]),
    ("Italy", "Turkey", ITALY_MID, "ion c apu-gre", [("order", "Ionian Sea", "convoy", "Apulia", "Greece")]),
    ("Italy", "Turkey", ITALY_MID, "tys-wes, ven h, ion s aeg-gre", [
        ("order", "Tyrrhenian Sea", "move", None, "Western Mediterranean"), ("order", "Venice", "hold", None, None),
        ("order", "Ionian Sea", "support", "Aegean Sea", "Greece")]),
    ("Italy", "Austria", ITALY_MID, "don't move to tyr or tri", [("dmz", "Trieste", "Tyrolia")]),
    # territories written out in full
    ("France", "England", START, "Please move your army in Paris to Picardy, and hold Marseilles.", [
        ("order", "Paris", "move", None, "Picardy"), ("order", "Marseilles", "hold", None, None)]),
    ("France", "Germany", START, "Could Marseilles support my army in Munich into Burgundy?", [
        ("order", "Marseilles", "support", "Munich", "Burgundy")]),
    ("France", "England", START, "Please keep out of the English Channel this year.", [("dmz", "English Channel")]),
    ("France", "England", FRANCE_MID, "Have your fleet in the English Channel convoy the army in Picardy to London.",
     [("order", "English Channel", "convoy", "Picardy", "London")], [("order", "Picardy", "move", None, "London")]),
    ("Russia", "England", RUSSIA_START, "Move the fleet in St. Petersburg to the Gulf of Bothnia.", [
        ("order", "St. Petersburg", "move", None, "Gulf of Bothnia")]),
    # standing goals
    ("France", "England", FRANCE_MID, "focus on italy", [("directive", "attack", "Italy", True)]),
    ("France", "England", FRANCE_MID, "concentrate on germany", [("directive", "attack", "Germany", True)]),
    ("France", "England", FRANCE_MID, "go after germany", [("directive", "attack", "Germany", False)]),
    ("France", "England", FRANCE_MID, "attack italy only", [("directive", "attack", "Italy", True)]),
    ("France", "England", FRANCE_MID, "leave germany alone", [("directive", "avoid", "Germany", False)]),
    ("Italy", "Turkey", ITALY_MID, "take tri", [("directive", "take", None, False, "Trieste")]),
    # questions about our plans, goals and strategy (and one that isn't)
    ("France", "England", START, "what are your plans?", [("plans",)]),
    ("France", "Germany", START, "where is mar going this turn", [("plans",)]),
    ("France", "Germany", START, "are you going to attack me?", [("plans",)]),
    ("France", "England", FRANCE_MID, "so who are you going after?", [("plans",)]),
    ("Italy", "Austria", ITALY_MID, "what do you think we should do about turkey", [("plans",)]),
    ("France", "England", START, "how long have you been playing diplomacy?", []),
    # read in the light of the conversation: the earlier messages (speaker, text), then the new one
    ("France", "England", START, [("England", "move out of par"),
                                  ("France", "Happy to, but I'll keep it where it is.\n\nOrders: A Par H."),
                                  "I said move out, not hold"],
     [("order", "Paris", "leave", None, None)]),
    ("France", "Italy", START, [("Italy", "mar-spa"), ("France", "Will do.\n\nOrders: A Mar - Spa."),
                                "actually make it a hold instead"],
     [("order", "Marseilles", "hold", None, None)]),
    ("France", "England", START, [("England", "par-pic"), ("France", "Of course.\n\nOrders: A Par - Pic."),
                                  "sorry, I meant bur"],
     [("order", "Paris", "move", None, "Burgundy")]),
    # earlier turns' orders are over: (speaker, text, turn) for a message from another turn
    ("France", "England", FRANCE_A1901, SPRING_1901 + ["A Bur support A Yor -> Bel (via convoy)"],
     [("order", "Burgundy", "support", "Yorkshire", "Belgium")]),
    ("France", "England", FRANCE_A1901, SPRING_1901 + [
        ("England", "A Bur support A Yor -> Bel (via convoy)", 1),
        ("France", "Thank you for the support request, England. I'm happy to have A Bur support A Mar S (supports) "
                   "A Par (Par) -> Bur. Unfortunately, A Bur can't support A Yor -> Bel (via convoy) as it's already "
                   "supporting another move. Let's keep working together!", 1),
        "A Bur support A Yor -> Bel (via convoy)"],
     [("order", "Burgundy", "support", "Yorkshire", "Belgium")]),
]


class Recording:
    """The model, keeping its last answer."""

    def __init__(self, llm):
        self.llm, self.last = llm, None

    def chat_json(self, *a, **k):
        self.last = self.llm.chat_json(*a, **k)
        return self.last

    def chat(self, *a, **k):
        return self.llm.chat(*a, **k)


def board(gmap, game_json, country, units):
    if isinstance(units, tuple):        # (units, turn)
        units, turn = units
        return make_state(gmap, game_json, country, units=units, turn=turn,
                          turn_text=f"{'Spring' if turn % 2 == 0 else 'Autumn'}, {1901 + turn // 2}")
    return make_state(gmap, game_json, country, units=units)


def readings(gmap, interp) -> set:
    n = lambda t: gmap.name(t) if t else None   # noqa: E731
    out = set()
    for p in interp.proposals:
        if p.type == "order":
            out.add(("order", n(p.unit), p.action, n(p.frm), n(p.to)))
        elif p.type == "support_request":     # the same as a support order that names none of our units
            out.add(("order", None, "support", n(p.frm), n(p.to)))
        elif p.type == "dmz":
            out.add(("dmz", *sorted(n(t) for t in p.territories)))
        elif p.type == "directive":
            out.add(("directive", p.action, gmap.country_name(p.against) if p.against else None, bool(p.exclusive),
                     *sorted(n(t) for t in p.territories)))
        elif p.type == "plans":
            out.add(("plans",))
    return out


def read_case(case, runs: int, settings, gmap, game_json) -> tuple[int, list[str]]:
    """Read one message `runs` times; returns (right readings, lines to print)."""
    country, sender, units, text, expected, *maybe = case
    history = []
    if isinstance(text, list):
        history, text = text[:-1], text[-1]
    llm = make_llm(settings)
    s = board(gmap, game_json, country, units)
    want = {tuple(x) for x in expected}
    allowed = want | {tuple(x) for x in (maybe[0] if maybe else [])}
    got_right, wrong = 0, []
    for _ in range(runs):
        raw = Recording(llm)
        mem = GameMemory(game_id=1, country=s.me)
        for who, said, *turn in history:
            mem.add_message(COUNTRIES[sender], who, said, turn[0] if turn else s.turn)
        nego = Negotiator(raw, s, mem, persona="obedient")
        try:
            got = readings(gmap, nego.interpret(COUNTRIES[sender], text))
        except LLMError as exc:
            got = {("error", str(exc)[:60])}
        if want <= got <= allowed:
            got_right += 1
        else:
            wrong.append((got, raw.last))
    lines = [f"{got_right}/{runs}  {country:<7} <- {sender:<7} {text}"]
    if wrong:
        lines.append(f"        want {sorted(want)}")
        for got, raw in wrong:
            lines.append(f"        got  {sorted(got, key=str)}")
            lines.append(f"        model said {json.dumps(raw.get('proposals') if isinstance(raw, dict) else raw)}")
    return got_right, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1, help="readings per message (the model samples)")
    ap.add_argument("--jobs", type=int, default=4,
                    help="messages read at once (match the model server's parallel requests, e.g. OLLAMA_NUM_PARALLEL)")
    ap.add_argument("--only", default="", help="only messages containing this text")
    ap.add_argument("-v", "--verbose", action="store_true", help="show every wrong reading")
    ap.add_argument("--llm", default="", help="a model from [llms.NAME] in the config (default: [llm])")
    ap.add_argument("-c", "--config", action="append", help="settings file(s), as for `diplobot run`")
    args = ap.parse_args()
    cfg = Config.load(args.config)
    if args.llm and args.llm not in cfg.llms:
        raise SystemExit(f"No [llms.{args.llm}] in the config")
    settings = cfg.llm_settings(args.llm)
    gmap = GameMap(json.loads((FIX / "classic_variant.json").read_text()))
    game_json = json.loads((FIX / "s1901_game.json").read_text())
    cases = [c for c in CASES if args.only in (c[3][-1] if isinstance(c[3], list) else c[3])]
    print(f"model {describe(settings)}, {len(cases)} message(s), {args.runs} run(s) each, "
          f"{args.jobs} at a time", flush=True)
    right = 0
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for got_right, lines in pool.map(lambda c: read_case(c, args.runs, settings, gmap, game_json), cases):
            right += got_right
            print("\n".join(lines if args.verbose else lines[:1]), flush=True)
    total = len(cases) * args.runs
    print(f"\n{right}/{total} readings right ({100 * right / max(total, 1):.0f}%) "
          f"in {time.monotonic() - started:.0f}s")


if __name__ == "__main__":
    main()
