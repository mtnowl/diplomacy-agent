# Configuration and operation

## Where settings live

Everything except secrets is in the repository:

| File | Committed | Contents |
| --- | --- | --- |
| `diplobot.toml` | yes | The settings and the bots (account names, personas, planners), with comments. `docker compose restart bots` picks up changes. |
| `configs/*.toml` | yes | Variations layered on top with `-c diplobot.toml -c configs/NAME.toml`. Tables merge key by key; a `[[bots]]` list replaces the base one. |
| `.env` | yes | Settings for the docker stack only: `PLAYER_NAME` / `PLAYER_PASSWORD`, `WEBDIP_DIR`, `DIPLOBOT_LLM_MODEL`. |
| `diplobot.local.toml` | no | Your own changes, read after `diplobot.toml`. |
| `keys.toml` | no | API keys by account name under `[keys]`, the `[tester]`'s key, and `[llm] api_key` / `oauth_token`. `local setup` writes it for a local stack. `keys_file` or `DIPLOBOT_KEYS_FILE` moves it. |

The variations in `configs/`:

- `compare-planners.toml`: one bot on the policy network against six on the heuristic planner, in no-press games
  (the strength test).
- `obedient-test.toml`: six obedient bots and a tester account to command them from the command line.
- `claude-england.toml`: England reads and writes with Claude Haiku through Claude Code.

## Main settings

- `negotiation_seconds`: how long bots talk before readying their movement orders. Orders are saved from the
  first poll, so nothing is missed if the deadline comes first. Once every human player is ready, the bots ready
  up straight away; `ready_check_seconds` is how often they check for that between polls.
- `max_replies_per_phase` / `max_openers_per_phase`: message limits, so bots don't flood you. Obedient bots,
  which only answer, reply to every message.
- `parallel_bots`: how many bots can work on a game at once (4). Match it to the model server's parallel requests.
- `planner`: `"policy"` (the default: the policy network) or `"heuristic"`. A `[[bots]]` entry can set its own,
  e.g. to compare the two. `DIPLOBOT_PLANNER` overrides the default. `run` refuses to start if a policy bot has no
  service to talk to.
- `[policy]`:
  - `url` of the policy service (`DIPLOBOT_POLICY_URL` overrides it);
  - `samples`: order sets drawn per decision;
  - `temperature`;
  - `startup_wait_seconds`: how long `run` waits for the service.

  The service's `POLICY_MODEL` environment variable picks the checkpoint: `/models/diplodocus_high_rl_policy.ckpt`
  (the default) or `/models/no_press_human_imitation_policy.ckpt`.

## Language models

- `[llm]`: the model server and model. It can be any OpenAI-compatible chat completions server: Ollama
  (`http://localhost:11434/v1`), llama.cpp (`http://localhost:8080/v1`), LM Studio (`http://localhost:1234/v1`),
  or a hosted one, with its `api_key` in `keys.toml`. `enabled = false` (or `--no-llm`) is only for no-press games:
  without a model, bots can't read messages.
- `[llms.NAME]`: other named models. Each starts from `[llm]` and changes what it sets. A `[[bots]]` entry picks
  one with `llm = "NAME"`. `[country_llm]` picks one for a country (`England = "haiku"` or `Eng = "haiku"`),
  whichever account plays it, and wins over the bot's choice.
- `[coach_llm]`: the coach's model. It starts from `[llm]`, so the coach can be pointed at something stronger
  without changing the bots.
- `provider = "claude-code"` runs the `claude` command line, so it uses whatever Claude Code is signed in with
  (e.g. a Claude subscription). Set `model` to `haiku`, `sonnet`, `opus` or a full model name, and `effort` to
  `low`, `medium`, `high`, `xhigh` or `max`.
  - **In the bots container:** run `claude setup-token` on your own machine and put the token in `keys.toml` as
    `[llm] oauth_token = "..."`.
  - **Outside docker:** `claude` uses its own login and needs no token.

## Personas

`[[bots]] persona` is either a preset name or a sentence describing the bot's voice. A bot with a voice sentence
negotiates the standard way, weighing every proposal on its merits. `voice` optionally overrides a preset's
default voice.

| Preset | Behaviour |
| --- | --- |
| `obedient` | Agrees to anything a human player asks, and refuses only what the rules make impossible, saying why. That covers peace, alliances (turning on whoever they name), DMZs (moving out if it's already there), supports, orders for its own units (move, hold, move out, support, convoy), goals (attack, leave alone, take, defend) and draws. It never proposes anything itself and ignores betrayals. Asked about its plans, it answers from the orders it will really give. A player's goals come before its own. |
| `coach` | Runs on a player's own account and plays nothing: no orders, messages or votes. Answers that player's questions on a web page from what they can see, plus the planner's view of the position. |

## Commands

Run as `python -m diplobot COMMAND`. Any command takes `-c FILE [-c FILE ...]` to read those settings files instead
of `diplobot.toml` + `diplobot.local.toml`; later files win.

| Command | What it does |
|---|---|
| `run [--once] [--game N] [--no-llm]` | Play: poll the server and act for every configured account (and serve the coach) |
| `coach [--port N]` | Serve only the coach's web page |
| `check --game N` | Submit every generated order in game N and verify the server accepts each one (overwrites the bots' saved orders for that phase) |
| `say --game N --to France "message" [--wait 120]` | Send a message as the `[tester]` account and wait for the reply |
| `local setup [--tester NAME]` | Create the configured bots' accounts (and the tester's) on the docker stack, and write their API keys to `keys.toml` |
| `local player NAME --password PW` | Create an admin account to log on to the site with |
| `local create-game [--bots 7] [--human NAME] [--with-tester] [--phase-minutes N] [--press P]` | Create and start a game with the first N configured bots |
| `local make-admin NAME` | Make a registered user an admin |
| `local unpause` | Re-enable game processing after the stack has been down for a while |

## The docker stack

`compose.yml` includes webDiplomacy's own `docker-compose.yml` unchanged and adds:

| Service | Role |
| --- | --- |
| `board` | Builds webDiplomacy's game board (first run only) |
| `init` | Waits for webDiplomacy's install, re-enables game processing, fills in the variant info that "choose your country" needs, and creates your account (`tools/wd_init.php`) |
| `ollama`, `ollama-pull` | The local model server, and the first download of the model `diplobot.toml` names |
| `policy` | The policy network (`policy/`) |
| `bots` | Creates the bots' accounts, writes their keys to `keys.toml`, plays every game they're in, and serves the coach |
| `queue` | Keeps full press available on "Create a new game against bots" |
| `ready` | Prints the URL and your log-on, then exits |

The `init` and `queue` services exist because a fresh webDiplomacy install refuses to process games until an
admin clicks "Continue processing now". It also leaves the variant info empty, so `botgamecreate.php` refuses
every country but Random, and it only offers full press to users holding a place in the bot game queue.

The policy service and the coach publish their ports on `127.0.0.1` only, and Ollama isn't published at all. The
coach shows your private messages, so keep it that way. The default log-on (`player` / `diplomacy`) and
webDiplomacy's database password are development defaults for a local stack. Change them (`PLAYER_PASSWORD`, and
webDiplomacy's own settings) before exposing the stack to a network.

The bots play every active game their accounts are in, so old games share the model's time with yours.

## Without docker for the bots

```bash
cd ../webDiplomacy && docker compose --profile core up -d     # wait for READY in gamemaster-entrypoint.txt
cd -
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m diplobot local setup                      # diplobot.toml's bots get accounts; keys -> keys.toml
docker compose up -d policy                                   # the policy network, on localhost:8765
.venv/bin/python -m diplobot local player me --password secret   # an account to log on with
.venv/bin/python -m diplobot run                              # leave this running
```

You'll also need a local model server, for example:

```bash
docker run -d --name ollama -p 127.0.0.1:11434:11434 -v ollama:/root/.ollama ollama/ollama
```

```bash
docker exec ollama ollama pull qwen2.5:7b
```

`qwen2.5:3b` is about twice as fast on a CPU, with somewhat clumsier prose.

Then log on at http://localhost:43000 and create the game on http://localhost:43000/botgamecreate.php. Full press
needs a place in the bot game queue: follow the page's "join the queue" link. Or have diplobot create the game:

```bash
.venv/bin/python -m diplobot local create-game --bots 6 --human me --phase-minutes 1440
```

To watch bots play each other (with no press, since bots only talk to humans):
`local create-game --bots 7 --phase-minutes 60`.

## Playing on any webDiplomacy server

Only the site URL and API keys are needed:

1. Ask the site's admin for an API key for each bot account (a row in `wD_ApiKeys`).
2. Name the accounts in `diplobot.toml` (or `diplobot.local.toml`), along with `server_url`.
3. Put the keys in `keys.toml` under `[keys]` (`account = "key"`).
4. Run `python -m diplobot run`.

The bot plays every active game its accounts are members of. Bot accounts can join open games with `game/join`.
Check the site's rules on bots before running one on a public server.
