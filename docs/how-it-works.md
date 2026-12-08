# How diplobot works

diplobot reads the game from webDiplomacy's API and public game files (`game/playercontext`, `game.json`,
`history.json`, `variant.json`), builds a `GameState`, and on every poll:

1. reads and answers messages from human players (`press.py`),
2. chooses orders that respect whatever it has agreed to (`policy.py` or `strategy.py`), and
3. submits them (`bot.py`): orders are saved straight away and marked ready after the negotiation window, or as
   soon as every human player is ready.

## Legal orders

Orders are only ever chosen from `orders.py`'s generators. These follow webDiplomacy's own checks in
`board/orders/*.php`:

- moves along coastal borders, coast-specific for fleets;
- supports along borders with the coasts removed;
- convoys along chains of the bot's own fleets;
- retreats away from the attacker's origin and from standoffs;
- builds on owned, empty home centres.

`python -m diplobot check --game N` submits every option the bot can generate to a live game and confirms that the
server keeps each one. After every submission the bot also checks that the server kept all of its orders.

## Negotiation: the model talks, the engine decides

The language model turns each incoming message into structured proposals: peace, alliance, DMZ, support request,
orders, goals or a draw. It sees the board and the recent conversation, so replies that only make sense in
context work too (*"all of them"*, *"I said move out, not hold"*). The engine then decides, in code:

- Is it legal? Can one of the bot's units actually give that support?
- Is it sensible? Is that DMZ somewhere the bot needs?
- Is the sender trustworthy, given their history?

The agreements it accepts are recorded, and the model writes an in-character reply. If the model can't write a
reply, a template stands in. If it can't read a message, the message waits for the next poll, and no orders are
submitted for that game in the meantime, so the bot never plays on a message it hasn't understood.

Bots also open conversations and propose deals, within limits: each proposes peace to a player only once, and
after the first spring a bot starts a conversation only to offer peace or an alliance. Bots only negotiate with
human players; in an all-bot game there is no press at all.

**Betrayal.** After each turn the bot compares the history with its agreements. If someone breaks an agreement, it
tells them so, lowers their trust and treats them as an enemy.

## Choosing orders: a policy network under constraints

The default planner is the policy network from Meta's
[diplomacy_cicero](https://github.com/facebookresearch/diplomacy_cicero): Diplodocus, reinforcement learning
regularised towards human play. It has 8M parameters and takes about 15 ms per decision on a CPU. `policy/` builds
only the parts it needs (the dipcc engine, the model code and two checkpoints) into a CPU-only image, and
`policy/server.py` serves it over HTTP.

For each unit, the bot sends the orders it may be given:

- its legal options from `orders.py`,
- minus what its agreements and goals rule out: DMZs, the units and centres of powers it is sparing, or moving off
  a place it was told to defend,
- or just the order it promised. A promise to "move out" allows only moves out, and avoids any place that was
  named.

The service deletes every other candidate before the network decodes. Since the network picks one unit at a time,
it plays the other units around the fixed orders, so a promise is always kept and the rest of the position is
still played well. Attack and take goals choose among the network's samples, which are drawn more widely while a
goal is active. For example, "attack Italy only" sends Austria's opening fleet to Venice instead of Albania. Among
otherwise equal samples, one that uses a support someone promised the bot gets a small bonus.

The network samples with a seed for each bot and phase, so the plan a reply previews is the plan that's ordered.

There is no silent fallback: if the service is down, the map isn't Classic, or an answer can't be played, the bot
logs an error and submits nothing for that game until its next poll.

`planner = "heuristic"` uses `strategy.py`'s own planner instead. It knows the rules and plays sensibly, but isn't
strong (see [Validation](#validation)).

## Orders and goals from players

**Orders.** A player can write orders in a message: *"rum-bud, tri s rum-bud"*, *"move Paris to Picardy"*,
*"hold bla"*, *"move out of Denmark"*, *"get out of the Balkans"*, *"nth convoys lon-bel"*. An agreed order is
given exactly as promised and nothing later in planning may change it. The reply ends with the orders as they will
be entered, and a broken promise is logged as a warning.

**Goals.** Vaguer instructions (*"attack Italy only"*, *"go after Turkey"*, *"leave Austria alone"*, *"take
Belgium"*, *"defend Munich"*, *"never mind Italy"*) become standing goals. They weigh the planner's choices until
called off; a "take" lapses once the place is the bot's, or after two years. "Only" spares every other power
without trusting it. Explicit orders still come first. The reply ends with the orders the goal leads to this turn,
so the player can correct them.

**The bot's own goals.** Each bot also picks goals of its own:

- a neighbour to expand against: the weakest one with the most centres next to its units, among powers it has no
  pact with and wasn't told to leave alone;
- up to three centres to go for: unowned ones and that neighbour's, within two moves.

It reviews them each spring, keeping its target unless another is clearly better. It replaces a goal in any phase
once it is done or no longer fits. Its own goals weigh less than a player's. For the obedient persona, a player's
attack or take goal comes first: the bot's own target waits until the player's goal ends. Players can change the
bot's goals too: *"stop attacking Italy"* means leaving Italy alone; *"forget Venice"* drops Venice for good.

## The coach

The coach (`coach.py`) is the same bot, seen from the player's side of the board. It signs in with the player's
API key, so the loader gives it exactly what the player sees: the board, the turn history, the player's private
and public messages, and the orders they have saved but not yet readied. It reads these again before every answer.

On top of that it runs the bots' planning for the player: the policy network's orders for the player's units,
steered by the goals a bot would choose in that position, and each other power played in turn to predict their
orders. All of that goes to the language model with the question and the conversation so far. The coach never
plays: it submits no orders, sends no messages and casts no votes. Because the predictions come from the same
network the bots play with, they are a strong hint against these bots in particular.

## Memory

Each bot keeps a small JSON file per game (`data_dir/<bot>/game-<id>.json`) with its agreements, trust,
conversations and goals, so it can be stopped and restarted at any time. A message sent again is answered again
rather than being mistaken for one already handled.

## Concurrency

Every bot runs on its own thread, so one waiting on the model doesn't hold up the others. At most `parallel_bots`
(4 by default) work on a game at once, matching the model server's parallel requests (`OLLAMA_NUM_PARALLEL=4` in
`compose.yml`).

## Validation

Checked against a local webDiplomacy docker stack (November 2026):

- **Rule fidelity.** `check` ran on movement phases from Spring 1901 to mid-game, on a retreat phase and on a builds
  phase. The server kept every generated option (900 in total, including convoys and fleets on split coasts).
- **A full-press bot game.** Seven bots with `qwen2.5:3b` played from 1901 to 1910 with no rejected orders:
  negotiation, convoys, supported attacks, dislodgements, retreats and builds, all adjudicated by the server.
- **Negotiating with a human.** A human negotiated in plain English with a bot:
  - they agreed a peace and a DMZ, which the bot then respected in its orders;
  - an impossible support request was refused with the reason;
  - a legal support request was accepted and actually ordered;
  - a broken DMZ was noticed and called out the next turn.
- **Strength.** Six no-press games were played with one country on the network against six on the heuristic
  planner (`configs/compare-planners.toml`). The network won five of them (England, France, Italy, Germany and
  Turkey, with 18 to 20 centres between 1908 and 1917). In the sixth (Austria) the board stalled with the network
  tied for the most centres. A seventh game, with every country on the network, ran past 1910. No order was
  rejected.
- **Obedience on the network.** In a press game with six obedient bots, a human asked France to play
  A Paris → Picardy, and France did. The network then moved A Marseilles to Burgundy rather than supporting Paris
  there. Austria supported the human's Warsaw → Galicia. Turkey, asked to keep the Black Sea empty, took its fleet
  to Constantinople instead.
- **Reading accuracy.** `tools/eval_reading.py` measures how well a model reads terse messages. Run it in the bots
  container with `docker compose exec -T bots python tools/eval_reading.py`, or add `--llm NAME` to test another
  model.

On a CPU without a GPU, `qwen2.5:3b` takes roughly 5 to 15 seconds per message and `qwen2.5:7b` roughly 10 to 30.
The 7B writes noticeably better and follows its instructions more closely.

## Known limits

- The policy network knows only the Classic map; use the heuristic planner for others. Only Classic has been
  tested. The code reads any variant's `variant.json`, but webDiplomacy restricts API bots to variants 1, 15 and 23.
- The network plays without search, because Diplodocus's search needs a GPU and minutes per move. It plays like a
  strong human's first instinct rather than like full Diplodocus.
- Of what other powers have promised the bot, the planner takes only promised supports into account.
- The bot can only choose orders that `orders.py` generates. It never convoys through another power's fleets or
  through a longer chain than the shortest one, and it never supports a convoyed move.
- Public (global) press is read but not answered.
