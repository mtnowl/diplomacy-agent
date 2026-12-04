"""Personas: how a bot sounds (its voice) and how it negotiates (its behaviour).

A bot's `persona` in the config is either the name of a preset below or a free-text voice, which gets the standard
behaviour: the engine weighs every proposal on its merits. Presets change what the bot agrees to, not just how it
writes; `voice` in the config overrides a preset's default voice.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Persona:
    name: str                   # preset name, or "standard" for a free-text voice
    voice: str                  # personality the language model writes in
    obedient: bool = False      # agrees to whatever a human player asks, as far as the rules allow
    summary: str = ""           # one line for docs and logs
    holds_grudges: bool = True  # notices broken agreements, says so, and treats the offender as an enemy
    takes_initiative: bool = True   # opens conversations and proposes deals of its own
    shares_plans: bool = False  # answers questions about its plans, goals and strategy openly, from the orders it
                                # will really give; otherwise it keeps its plans to itself
    puts_players_first: bool = False    # a player's attack or take goals take clear priority over its own: while
                                        # one is active, its own target waits and it only goes for centres that
                                        # don't compete (unowned ones, or a power it was told to attack)
    coaches: bool = False       # runs on a player's own account and advises them when asked (coach.py): it plays
                                # nothing itself (no orders, no messages, no votes)


STANDARD_VOICE = "a pragmatic, friendly but shrewd diplomat"

PRESETS: dict[str, Persona] = {
    "obedient": Persona(
        name="obedient",
        voice="an eager-to-please, deferential diplomat who happily goes along with whatever is asked",
        obedient=True,
        summary="agrees to anything a human player asks (peace, alliances, DMZs, supports, orders, draws), "
                "refusing only what the rules make impossible; never proposes anything itself, ignores "
                "betrayals, and tells players its plans when asked",
        holds_grudges=False,
        takes_initiative=False,
        shares_plans=True,
        puts_players_first=True,
    ),
    "coach": Persona(
        name="coach",
        voice="a seasoned, candid Diplomacy coach who explains the reasons behind every suggestion",
        coaches=True,
        summary="runs on your own account and answers your questions about the game from what you can see "
                "(the board, your messages, your saved orders); never plays or talks to anyone itself",
        holds_grudges=False,
        takes_initiative=False,
        shares_plans=True,
    ),
}


def resolve(spec: str | None, voice: str | None = None) -> Persona:
    """A preset by name (case-insensitive), or a standard persona with `spec` as its voice."""
    key = (spec or "").strip().lower()
    if key in PRESETS:
        p = PRESETS[key]
        return replace(p, voice=voice) if voice else p
    return Persona("standard", voice or (spec or "").strip() or STANDARD_VOICE)
