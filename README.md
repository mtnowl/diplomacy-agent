# diplobot: a full-press Diplomacy bot for webDiplomacy

diplobot plays full-press Diplomacy on a webDiplomacy server, including a local docker install. It negotiates with
other players in natural language using a language model that runs on your own machine (Ollama, llama.cpp,
LM Studio or anything else with an OpenAI-compatible API), and it always submits legal orders.

It is not a strong player. It knows the rules, plays sensible heuristic moves, makes and keeps agreements, and
remembers who betrayed it.

## How it works

```
 webDiplomacy (api.php + public game files)
        │  game/playercontext, game.json, history.json, variant.json
        ▼
 loader ──► GameState ──► orders.py: every legal order for each unit (mirrors the server's validation)
                 │                         │
                 │                         ▼
                 │        strategy.py: heuristic planner picks orders from the legal options,
                 │                     shaped by agreements (peace, DMZs, promised supports)
                 ▼
 press.py: LLM turns incoming messages into structured proposals ──► engine decides (legal? sensible?
           trustworthy?) ──► LLM writes an in-character reply. Also opens conversations and calls out
           betrayals. Falls back to keyword parsing and template messages if no model is reachable.
                 │
                 ▼
 bot.py: game/sendmessage, game/orders (saved straight away, marked ready after the negotiation window)
```

- **Valid moves.** Orders are only ever chosen from `orders.py`'s generators, which follow webDiplomacy's own checks
  in `board/orders/*.php`: moves along coastal borders (coast-specific for fleets), supports along de-coasted
  borders, convoys along chains of our fleets, retreats away from the attacker's origin and standoffs, builds on
  owned, empty home centres. `python -m diplobot check --game N` submits every option the bot can generate to a
  live game and confirms the server keeps each one. After every submission the bot also checks that the server
  kept all of its orders.
- **Natural language.** The model does the language, the engine does the deciding. A message like *"Could you
  support my army in Ruhr into Belgium? Let's keep Burgundy empty."* becomes `support_request Ruhr→Belgium` and
  `dmz Burgundy`; the engine checks that one of our units can legally give that support and that Burgundy isn't
  somewhere we need, records the agreements, and the model writes the reply. Promised supports are then actually
  ordered, and agreed DMZs and peace are respected by the planner. If someone breaks an agreement, the bot notices
  from the turn history, tells them so, and treats them as an enemy.
- **Memory.** Each bot keeps a small JSON file per game (`data_dir/<bot>/game-<id>.json`) with agreements, trust,
  conversations and bookkeeping, so it can be stopped and restarted at any time.

## Requirements

- Python 3.11+ and `requests` (`pip install -r requirements.txt`)
- A webDiplomacy server. For the local docker stack, a checkout of webDiplomacy with docker.
- A local model server. With docker: `docker run -d --name ollama -p 127.0.0.1:11434:11434 -v ollama:/root/.ollama
  ollama/ollama` then `docker exec ollama ollama pull qwen2.5:7b`. `qwen2.5:3b` is about twice as fast on a CPU
  with somewhat clumsier prose. Any OpenAI-compatible endpoint works; set `[llm] base_url` and `model`.

## Quick start with a local webDiplomacy docker stack

```bash
# 1. Start webDiplomacy (in its checkout) and wait for READY in gamemaster-entrypoint.txt
cd ~/webDiplomacy && docker compose --profile core up -d

# 2. Set up diplobot
cd ~/diplomacy-agent
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m diplobot local setup --bots 6        # bot accounts dipgpt1..6 + API keys -> config.toml

# 3. Run the bots (leave this running)
.venv/bin/python -m diplobot run
```

`local setup` creates bot accounts with API keys in the dev database, lets the gamemaster process games (a fresh
install refuses to until an admin clicks "Continue processing now"), and writes `config.toml`. It is safe to run
again; existing accounts and keys are reused.

Then play against them:

1. Register on http://localhost:43000/register.php. With the stock dev config, the links at the top of
   webDiplomacy's `docker-compose.yml` register accounts without needing mail.
2. Make yourself admin if you like: `.venv/bin/python -m diplobot local make-admin <your username>`.
3. **Either** go to http://localhost:43000/botgamecreate.php, pick Classic, tick full press and create the game:
   webDiplomacy seats the `dipgpt*` bot accounts automatically.
   **Or** have diplobot create it: `.venv/bin/python -m diplobot local create-game --bots 6 --human <you>
   --phase-minutes 1440`.
4. Open the board, write to the bots in the press panel, and enter your orders. In bot games the turn processes
   as soon as everyone is ready; the bots mark themselves ready after `negotiation_seconds` (or near the deadline).

To watch bots play each other: `local setup --bots 7`, then `local create-game --bots 7 --phase-minutes 60`.

## Using it with any webDiplomacy server

Only the site URL and API keys are needed. Ask the site admin for an API key per bot account (a row in
`wD_ApiKeys`), put them in `config.toml` (see `config.example.toml`), and run `python -m diplobot run`. The bot plays
every active game its accounts are members of. Bot accounts can join open games with `game/join`; on a dev stack
`local create-game` seats them directly.

## Commands

| Command | What it does |
|---|---|
| `run [--once] [--game N] [--no-llm]` | Play: poll the server and act for every configured account |
| `check --game N` | Submit every generated order in game N and verify the server accepts each one (overwrites the bots' saved orders for that phase) |
| `say --game N --to France "message" [--wait 120]` | Send a message as the `[tester]` account and wait for the reply |
| `local setup [--bots 6] [--tester NAME]` | Create bot accounts and API keys on the docker stack, write `config.toml` |
| `local create-game [--bots 7] [--human NAME] [--with-tester] [--phase-minutes N]` | Create and start a game |
| `local make-admin NAME` | Make a registered user an admin |
| `local unpause` | Re-enable game processing after the stack has been down for a while |

## Configuration

See `config.example.toml`. The main knobs:

- `negotiation_seconds`: how long bots talk before readying their movement orders (orders are saved from the
  first poll, so nothing is missed if the deadline comes first).
- `max_replies_per_phase` / `max_openers_per_phase`: message limits, so bots don't flood you or each other.
- `[llm]`: model server and model. `enabled = false` or `--no-llm` plays with template messages.
- `[[bots]] persona`: a sentence describing each bot's diplomatic style.

## Development

```bash
.venv/bin/python -m pytest          # unit tests: map, rules, planner, press decisions, memory
.venv/bin/python -m diplobot check --game 3   # rules vs. the live server
```

What has been checked against a local webDiplomacy docker stack (2026-11-19):

- `check` on movement phases from Spring 1901 to mid-game, a retreat phase and a builds phase: every generated
  option (900 in total, including convoys and split-coast fleets) kept by the server.
- A 7-bot full-press game with `qwen2.5:3b` played from 1901 to 1910 with no rejected orders: negotiation,
  convoys, supported attacks, dislodgements, retreats and builds, all adjudicated by the server.
- A human (the `tester` account) negotiating in plain English: a peace + DMZ deal that the bot then respected in
  its orders, an impossible support request refused with the reason, a legal support request accepted and
  actually ordered, and a broken DMZ noticed and called out the next turn.

On a CPU without a GPU, `qwen2.5:3b` takes roughly 5 to 15 seconds per message handled and `qwen2.5:7b` roughly
10 to 30; the 7B writes noticeably better and follows its instructions more closely.

`tools/wd_local.php` is the PHP helper `local create-game` pipes into the php-fpm container; it is never served.

Known limits: Classic map only is tested (the code reads any variant's `variant.json`, but webDiplomacy restricts
API bots to variants 1, 15 and 23); the planner doesn't search ahead; supports for other powers' convoyed moves
aren't offered; public (global) press is read but not answered.
