# diplobot: a full-press Diplomacy bot for webDiplomacy

diplobot plays full-press Diplomacy on a webDiplomacy server, including a local docker install. It negotiates with
human players in natural language using a language model that runs on your own machine (Ollama, llama.cpp,
LM Studio or anything else with an OpenAI-compatible API), and it always submits legal orders.

Its orders come from a policy network trained on human games: Meta's no-press Diplodocus model, run on the CPU in
its own container. The bot's negotiating sits on top: whatever it agrees to (a support, a demilitarised zone,
peace, or with the obedient persona whatever a human asks) is forced on the network, which plays the rest of the
bot's units around it. A simpler heuristic planner is there too, chosen per bot in the config. The bot makes and
keeps agreements, and remembers who betrayed it.

## How it works

```
 webDiplomacy (api.php + public game files)
        │  game/playercontext, game.json, history.json, variant.json
        ▼
 loader ──► GameState ──► orders.py: every legal order for each unit (mirrors the server's validation)
                 │                         │
                 │                         ▼
                 │        policy.py: the policy network (policy/server.py) picks orders, with agreements as
                 │                   constraints: promised orders forced, DMZs and friends' ground off limits.
                 │                   dipnet.py translates. (Or strategy.py's heuristic planner, if configured)
                 ▼
 press.py: LLM turns incoming messages into structured proposals ──► engine decides (legal? sensible?
           trustworthy?) ──► LLM writes an in-character reply. Also opens conversations and calls out
           betrayals. The model reads every message (a message it can't read waits for the next poll);
           replies fall back to templates if it can't write. Bots write territories as abbreviations.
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
- **Strategy.** The policy network (`policy/`, Meta's [Diplodocus](https://arxiv.org/abs/2210.05492) policy from
  [diplomacy_cicero](https://github.com/facebookresearch/diplomacy_cicero), 8M parameters, about 15 ms per decision
  on a CPU) chooses orders for every phase. For each unit the bot sends the orders it may be given: its legal
  options from `orders.py`, minus what its agreements and goals rule out (DMZs; the units and centres of powers
  it's sparing; moving off a place it was told to defend), or just the order it promised ("move out" allows only
  moves out, avoiding what was named). The service deletes every other candidate before the network decodes, so a
  promise is always kept, and the network, which picks one unit at a time, plays the others around it. Attack and
  take goals choose among the network's samples (drawn more widely while a goal is active): "attack Italy only"
  sends Austria's opening fleet to Venice instead of Albania. The network samples with the bot's per-phase seed,
  so the plan a reply previews is the plan that's ordered. There is no fallback: if the
  service is down, the map isn't Classic or an answer can't be played, the bot logs an error and submits nothing
  for that game until its next poll. The model files are licensed CC-BY-NC 4.0 (non-commercial).
  `planner = "heuristic"` uses `strategy.py`'s own planner instead (it knows the rules and plays sensibly, but
  isn't strong: in six no-press test games of one network-driven country against six heuristic ones, the network
  won five outright and was tied for the most centres when the sixth stalled).
- **Orders from players.** Orders written out in a message (*"rum-bud, tri s rum-bud"*, *"move Paris to Picardy"*,
  *"hold bla"*, *"move out of Denmark"*, *"get out of the Balkans"*, *"nth convoys lon-bel"*) are read by the model,
  which sees the board and the recent conversation, so replies that only make sense in context work too (*"all of
  them"*, *"I said move out, not hold"*). An agreed order is given exactly as promised: nothing later in planning may change
  it, the reply ends with the orders as they will be entered, and a broken promise is logged as a warning.
- **Goals from players.** Vaguer instructions (*"attack Italy only"*, *"go after Turkey"*, *"leave Austria alone"*,
  *"take Belgium"*, *"defend Munich"*, *"never mind Italy"*) become standing goals that weigh the planner's choices
  until called off (a "take" lapses once the place is ours, or after two years). "Only" spares every other power
  without trusting it. Explicit orders still come first. The reply ends with the orders the goal leads to this turn,
  so the player can correct them. Giving a bot goals doesn't stop it attacking that player; only being told to does.
- **Goals of its own.** Each bot also picks its own goals: a neighbour to expand against (the weakest one with the
  most centres next to its units, among powers it has no pact with and wasn't told to leave alone) and up to three
  centres to go for (unowned ones and that power's, within two moves). It reviews them each spring, keeping its
  target unless another is clearly better, and replaces a goal in any phase once it's done or no longer fits (the
  centre is taken, the power is gone, allied or to be left alone). They weigh the planner's choices like a
  player's goals, but less. For a persona that puts players first (obedient), a player's goals take clear priority:
  while a player's attack or take goal is active, the bot's own target waits and it only goes for centres that
  don't compete (unowned ones, or the attacked power's); its own goals come back when the player's end. Players can
  change them: *"stop attacking Italy"* about its own
  target means leaving Italy alone; *"forget Venice"* drops Venice and the bot doesn't go back to it unless asked.
  Only a persona that holds grudges favours powers that attacked it.
- **Memory.** Each bot keeps a small JSON file per game (`data_dir/<bot>/game-<id>.json`) with agreements, trust,
  conversations and bookkeeping, so it can be stopped and restarted at any time.

## Requirements

- Python 3.11+ and `requests` (`pip install -r requirements.txt`)
- A webDiplomacy server. For the local docker stack, a checkout of webDiplomacy with docker.
- The policy service: `docker compose up -d policy` builds it (several minutes the first time: PyTorch, the dipcc
  engine and about 250 MB of model files) and serves it on `localhost:8765`. Not needed if every bot is set to
  `planner = "heuristic"`.
- A local model server. With docker: `docker run -d --name ollama -p 127.0.0.1:11434:11434 -v ollama:/root/.ollama
  ollama/ollama` then `docker exec ollama ollama pull qwen2.5:7b`. `qwen2.5:3b` is about twice as fast on a CPU
  with somewhat clumsier prose. Any OpenAI-compatible endpoint works; set `[llm] base_url` and `model`.

## Quick start: everything in docker

With a checkout of webDiplomacy beside this one (`git clone https://github.com/kestasjk/webDiplomacy ../webDiplomacy`;
set `WEBDIP_DIR` in `.env` if it lives elsewhere):

```bash
docker compose up
```

That starts webDiplomacy (its own `docker-compose.yml`, included as it is), builds its game board, starts Ollama and
downloads the model, creates the accounts of the bots configured in `diplobot.toml` (and one for you), writes their API
keys to `keys.toml`, starts the bots and finally prints:

```
  webDiplomacy is up:  http://localhost:43000
  Log on as  player / diplomacy, or just open
    http://localhost:43000/botgamecreate.php?loginuser=player&loginpass=diplomacy
```

On "Create a new game against bots", name the game, pick Classic and **your country**, leave "Full-press" selected
and press Create: the other six countries are diplobot bots. Write to them in the board's press panel and enter your
orders; a turn moves on as soon as everyone is ready (bots ready up after `negotiation_seconds`, or within a couple
of seconds of you marking your orders ready, whichever comes first).

The first run takes a while (the database install, the board build, the policy network's image and a few GB of
language model); after that it's up in seconds. `docker compose up -d` runs it in the background; `docker compose logs ready` shows the URL again and
`docker compose logs -f bots` follows the bots.

### Your coach

Open http://localhost:43100 for a coach you can ask about your game: what to order, whether your saved orders have
a mistake, who seems to be lying, what to say to whom, or to draft a message for you to send. It is a diplobot bot
like the others with `persona = "coach"`, but it runs on **your** account (the `player` entry in `diplobot.toml`),
so it sees exactly what you see: the board, last turn's results, your private messages and the public ones, and the
orders you have saved on the board but not yet marked ready (it reads them again before every answer, and the page
every 20 seconds). On top of that it uses the bots' own planning from your side of the board: the policy network's
orders for your units, steered by the goals a bot would choose in your place, and the network's guess at what each
other power will order. The coach plays nothing and talks to nobody: it never submits orders, sends messages or
votes. Conversations are kept per game in `.diplobot/player/`.

It writes with its own model, `[coach_llm]` in `diplobot.toml`: that starts from `[llm]` (the local model) and
changes what it sets, so it can be pointed at something stronger without touching the bots, e.g. Claude through
Claude Code (`provider = "claude-code"`, `model = "sonnet"`; see `configs/claude-england.toml` for the token). On a
CPU the local model takes a minute or more per answer. If you log on with another name (`PLAYER_NAME`), change the coach entry's `name` to match. `python -m
diplobot coach` runs the page alone, outside docker (with `claude` using your own login). Keep in mind the
predictions come from the same network the bots play with, so against these bots they're a strong hint.

**Stop it with `docker compose stop`, not `down`.** webDiplomacy's database lives inside its container, so removing
the containers throws away every game and account.

The bots are configured in `diplobot.toml` (see [Configuration](#configuration)). The stack itself takes a few
settings from `.env` or the environment: `PLAYER_NAME` / `PLAYER_PASSWORD`, `WEBDIP_DIR`, and `DIPLOBOT_LLM_MODEL` to
try another model without editing `diplobot.toml` (`qwen2.5:3b` is about twice as fast on a CPU as the 7B). What each
service does is described at the top of `compose.yml`. The bots play every active game their accounts are in, so old games they're still in share the
model's time with yours.

Why the extra services: a fresh install refuses to process games until an admin clicks "Continue processing now",
leaves the variant info empty (so `botgamecreate.php` refuses every country but Random), and only offers full press
to users holding a place in the bot game queue. `init` (`tools/wd_init.php`) and `queue` take care of those.

### Without docker for the bots

```bash
cd ../webDiplomacy && docker compose --profile core up -d     # wait for READY in gamemaster-entrypoint.txt
cd -
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m diplobot local setup                    # diplobot.toml's bots get accounts; keys -> keys.toml
docker compose up -d policy                                  # the policy network, on localhost:8765
.venv/bin/python -m diplobot local player me --password secret   # an account to log on with
.venv/bin/python -m diplobot run                             # leave this running
```

Then log on at http://localhost:43000 and create the game on http://localhost:43000/botgamecreate.php (full press
needs a place in the bot game queue: follow the page's "join the queue" link), or have diplobot create it:
`.venv/bin/python -m diplobot local create-game --bots 6 --human me --phase-minutes 1440`.

To watch bots play each other (with no press: bots only talk to humans): `local create-game --bots 7 --phase-minutes 60`.
To compare the two planners, `configs/compare-planners.toml` seats one bot on the policy network against six on the
heuristic planner (the commands are at the top of the file).

## Using it with any webDiplomacy server

Only the site URL and API keys are needed. Ask the site admin for an API key per bot account (a row in
`wD_ApiKeys`), name the accounts in `diplobot.toml` (or a `diplobot.local.toml` beside it) along with `server_url`,
put the keys in `keys.toml` under `[keys]` (`account = "key"`), and run `python -m diplobot run`. The bot plays
every active game its accounts are members of. Bot accounts can join open games with `game/join`; on a dev stack
`local create-game` seats them directly.

## Commands

| Command | What it does |
|---|---|
| `run [--once] [--game N] [--no-llm]` | Play: poll the server and act for every configured account |
| any command `-c FILE [-c FILE ...]` | Read these settings files instead of `diplobot.toml` + `diplobot.local.toml` (later ones win) |
| `coach [--port N]` | Only the coaches' web page (`run` serves it too, beside the bots) |
| `check --game N` | Submit every generated order in game N and verify the server accepts each one (overwrites the bots' saved orders for that phase) |
| `say --game N --to France "message" [--wait 120]` | Send a message as the `[tester]` account and wait for the reply |
| `local setup [--tester NAME]` | Create the configured bots' accounts (and the tester's) on the docker stack; write their API keys to `keys.toml` |
| `local player NAME --password PW` | Create an account to log on to the site with (an admin) |
| `local create-game [--bots 7] [--human NAME] [--with-tester] [--phase-minutes N] [--press P]` | Create and start a game with the first N configured bots |
| `local make-admin NAME` | Make a registered user an admin |
| `local unpause` | Re-enable game processing after the stack has been down for a while |

## Configuration

Everything but secrets is in the repository:

- `diplobot.toml`: the settings and the bots (account names, personas, planners), commented. Edit it to change how
  the bots play; `docker compose restart bots` picks changes up.
- `configs/`: variations layered on top with `-c diplobot.toml -c configs/NAME.toml` (tables merge key by key; a
  `[[bots]]` list replaces the base one): `compare-planners.toml` (the planner comparison) and `obedient-test.toml`
  (obedient bots and a tester account to command them).
- `diplobot.local.toml` (optional, not committed): your own changes, read after `diplobot.toml`.
- `keys.toml` (not committed): API keys by account name under `[keys]`, the `[tester]`'s key, and an `[llm]
  api_key` for a hosted model. `local setup` writes it for a local stack; `keys_file` or `DIPLOBOT_KEYS_FILE` moves
  it.

The main knobs:

- `negotiation_seconds`: how long bots talk before readying their movement orders (orders are saved from the
  first poll, so nothing is missed if the deadline comes first). Once every human player is ready the bots ready up
  straight away; `ready_check_seconds` is how often they look for that between polls.
- `max_replies_per_phase` / `max_openers_per_phase`: message limits, so bots don't flood you (obedient bots, which
  only answer, reply to every message). Bots also never repeat
  an offer: each proposes peace to you once (again only after an agreed peace lapses), and after the first spring a
  bot only starts a conversation to offer peace or an alliance, never just to suggest a demilitarised zone.
- `parallel_bots`: every bot runs on its own, so one busy with the model doesn't hold up the others, and this many
  (4) can work on a game at once. Match it to the model server's parallel requests: compose.yml starts Ollama with
  `OLLAMA_NUM_PARALLEL=4`.
- `[llm]`: model server and model. The model reads every message: a message it can't read is left unanswered and
  read again next poll, with no orders submitted for that game meanwhile. `enabled = false` or `--no-llm` is only for no-press games: without a model, bots can't read
  messages. `tools/eval_reading.py` measures how well the configured model reads terse messages (run it in the
  bots container: `docker compose exec -T bots python tools/eval_reading.py`).
- `[llms.NAME]`, `[country_llm]`: other models for some bots or countries. Each `[llms.NAME]` starts from `[llm]`;
  `provider = "claude-code"` runs the `claude` command line, so it uses what Claude Code is logged in with (e.g. a
  Claude subscription), with `model = "haiku"` (or sonnet, opus, a full name) and `effort = "low"` (to `max`). A
  `[[bots]]` entry picks one with `llm = "NAME"`; `[country_llm]` picks one for a country (`England = "haiku"`, or
  `Eng`), whichever account plays it, and wins over the bot's. `configs/claude-england.toml` gives England Haiku at
  low effort. The bots container has Claude Code: sign it in by running `claude setup-token` on your machine and
  putting the token in `keys.toml` as `[llm] oauth_token = "..."` (run on your machine, `claude` uses its own
  login). `tools/eval_reading.py --llm NAME` measures that model.
- `planner`: how bots choose orders, `"policy"` (the default: the policy network) or `"heuristic"`; a `[[bots]]`
  entry can set its own, e.g. to compare the two. `DIPLOBOT_PLANNER` overrides the default. `run` refuses to start
  if a policy bot has no service to talk to.
- `[policy]`: `url` of the policy service (`DIPLOBOT_POLICY_URL` overrides it), `samples` (order sets drawn per
  decision; the most likely is played, with a small bonus for one that uses a support someone promised us),
  `temperature`, and `startup_wait_seconds` (how long `run` waits for the service). The service's `POLICY_MODEL`
  environment variable picks the checkpoint: `/models/diplodocus_high_rl_policy.ckpt` (the default) or
  `/models/no_press_human_imitation_policy.ckpt`.
- `[[bots]] persona`: a preset name, or a sentence describing the bot's voice (which plays the standard way: every
  proposal weighed on its merits). `voice` optionally overrides a preset's default voice. Presets:

  | Preset | Behaviour |
  | --- | --- |
  | `obedient` | Agrees to anything a human player asks: peace, alliances (and turns on whoever they name), DMZs (moving out if it's already there), supports, orders for its own units (move, hold, move out, support, convoy), goals (attack, leave alone, take, defend), draws. Refuses only what the rules make impossible, and says why. Never proposes anything itself (no openers, nothing new suggested in replies) and ignores betrayals: no accusations, no lost trust, no grudges. Shares its plans: asked what it will do, about its goals or strategy, it answers from the orders it will really give and lists them under its reply. Puts players first: while a player's attack or take goal is active, its own goals wait. |
  | `coach` | Runs on a player's own account and plays nothing: no orders, messages or votes. Answers that player's questions on a web page (see [Your coach](#your-coach)) from what they can see plus the planner's view of the position. |

Bots only negotiate with human players: they never message other bots and ignore messages from them, so in an
all-bot game there is no press at all.

## Development

```bash
.venv/bin/python -m pytest          # unit tests: map, rules, planners, DipNet translation, press decisions, memory
DIPLOBOT_POLICY_URL=http://localhost:8765 .venv/bin/python -m pytest tests/test_policy_live.py   # the real network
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

The policy network, checked the same way (2026-11-20):

- Six no-press games, one country on the network against six on the heuristic planner: the network won five
  (England, France, Italy, Germany, Turkey; 18 to 20 centres between 1908 and 1917); in the sixth (Austria) the
  board stalled with it tied for the most centres. A seventh game with every country on the network ran past 1910.
  No order was rejected and, once the service's handling of orders outside its vocabulary was fixed, no planning
  error occurred.
- A press game with six obedient bots on the network: asked by a human, France played A Paris -> Picardy (and the
  network moved A Marseilles to Burgundy instead of supporting Paris there), Austria supported the human's
  Warsaw -> Galicia, and Turkey, asked to keep the Black Sea empty, took its fleet to Constantinople instead.

On a CPU without a GPU, `qwen2.5:3b` takes roughly 5 to 15 seconds per message handled and `qwen2.5:7b` roughly
10 to 30; the 7B writes noticeably better and follows its instructions more closely.

`tools/wd_local.php` is the PHP helper `local create-game` pipes into the php-fpm container, and `tools/wd_init.php`
the one compose's `init` service and `local setup` / `local player` run; neither is ever served.

Known limits: the policy network knows only the Classic map (use the heuristic planner for others) and plays
without search (Diplodocus's search needs a GPU and minutes per move), so it plays like a strong human's first
instinct rather than full Diplodocus; it doesn't take into account what other powers have promised us beyond a
promised support; it can only choose orders `orders.py` generates, so it never convoys through another power's
fleets, through a longer chain than the shortest, or supports a convoyed move. Classic map only is tested (the code reads any variant's `variant.json`, but webDiplomacy restricts
API bots to variants 1, 15 and 23); the planner doesn't search ahead; supports for other powers' convoyed moves
aren't offered; public (global) press is read but not answered.
