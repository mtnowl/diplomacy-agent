# diplobot: a full-press Diplomacy agent

diplobot plays **full-press Diplomacy** against people on a [webDiplomacy](https://github.com/kestasjk/webDiplomacy)
server. It negotiates in plain English, keeps (and remembers) agreements, and always submits legal orders. It also
includes a **coach** that gives a human player advice about their own game.

It combines two kinds of model, each doing what it is good at:

- a **language model** (local through Ollama, any OpenAI-compatible server, or Claude through Claude Code) reads
  and writes messages, and
- a **policy network trained on human games** (Meta's no-press [Diplodocus](https://arxiv.org/abs/2210.05492)
  model, run on a CPU) chooses orders.

Between them sits a deterministic engine that makes every decision: which proposals to accept, what has been
promised, and who has broken their word.

> *"Could you support my army in Ruhr into Belgium? Let's keep Burgundy empty."*
>
> becomes `support_request Ruhr→Belgium` + `dmz Burgundy` → the engine checks that one of its units can legally
> give that support and that Burgundy isn't somewhere it needs → it records both agreements and replies in
> character → next turn it really orders the support, and the policy network plays its other units around it.

## Highlights

- **Agreements constrain the neural network.** Promises are passed to the policy network as hard constraints: it
  must play promised orders, and it may not enter demilitarised zones or attack an ally's ground. The network
  then plays the remaining units around those fixed orders, one unit at a time, so a promise is always kept.
- **Always-legal orders.** `orders.py` generates every legal order by following webDiplomacy's own PHP validation
  (coast-specific fleet moves, convoy chains, retreats, builds). A `check` command submitted all 900 generated
  options from a range of positions to a live server, and the server accepted every one.
- **The language model talks, the engine decides.** The model turns messages into structured proposals and writes
  the replies. Whether to accept is decided in code: is it legal, is it sensible, is the sender trustworthy?
  Betrayals are detected from the turn history and called out.
- **Players can command bots.** Players can give bots orders in terse notation (*"rum-bud, tri s rum-bud"*,
  *"nth convoys lon-bel"*) and standing goals (*"attack Italy only"*, *"defend Munich"*). Each reply ends with the
  exact orders the bot will enter.
- **A coach for the human.** A bot runs on the player's own account. It sees exactly what they see, including
  orders they've saved but not yet readied, and answers questions on a local web page: it flags mistakes, predicts
  other powers' moves and drafts messages.
- **Restartable and reproducible.** Each bot keeps its memory of a game in a small JSON file. Sampling uses a seed
  per phase, so the plan a reply previews is the plan that gets ordered.
- **One command to run everything.** `docker compose up` starts webDiplomacy, Ollama, the policy service, the bots
  and the coach.

## Architecture

```
 webDiplomacy server (JSON API + public game files)
        │
        ▼
 loader ──► GameState ──► orders.py   every legal order for each unit (mirrors the server's validation)
                │               │
                │               ▼
                │         policy.py ──HTTP──► policy/server.py   Diplodocus policy network (PyTorch, CPU)
                │           legal orders minus what agreements and goals rule out; promised orders forced
                │           (or strategy.py, a heuristic planner, per bot)
                ▼
 press.py   LLM: message ──► structured proposals ──► engine: accept? (legal / sensible / trusted)
            ──► LLM writes an in-character reply. Also opens talks and calls out betrayals.
                │
                ▼
 bot.py     saves orders straight away, marks them ready after the negotiation window;
            memory.py keeps agreements, trust and conversations per game
 coach.py   the same pipeline from the player's side, served at localhost:43100
```

| Component | What it does |
| --- | --- |
| `diplobot/press.py` | Negotiation: reads proposals, decides on them, writes replies, detects betrayals |
| `diplobot/orders.py`, `mapdata.py`, `state.py` | Board model and legal-order generation |
| `diplobot/policy.py`, `dipnet.py` | Constrained queries to the policy network and translation between notations |
| `diplobot/strategy.py` | Goals the bots choose for themselves, and the heuristic planner |
| `diplobot/coach.py`, `coach.html` | The coach's planning, prompts and web page |
| `diplobot/llm.py` | OpenAI-compatible and Claude Code backends |
| `policy/` | A slimmed-down build of Meta's `diplomacy_cicero` serving the policy network over HTTP |
| `tools/eval_reading.py` | Measures how accurately a given model reads terse Diplomacy messages |

The full design is in [docs/how-it-works.md](docs/how-it-works.md).

## Results

All tested against a local webDiplomacy server:

- **Strength:** in six no-press games with one country on the policy network against six on the heuristic
  planner, the network won five outright (18 to 20 centres). In the sixth the board stalled with the network tied
  for the most centres.
- **Legality:** a 7-bot full-press game ran from 1901 to 1910 with no rejected orders, through negotiation,
  convoys, supported attacks, retreats and builds.
- **Negotiation:** a human agreed a peace and a demilitarised zone with a bot, which then respected it. An
  impossible support request was refused with the reason, a legal one was accepted and actually ordered, and a
  broken DMZ was noticed and called out the next turn.
- **Speed:** the policy network takes about 15 ms per decision on a CPU. A local `qwen2.5:7b` takes 10 to 30 s
  per message.

## Quick start

You need Docker and a checkout of webDiplomacy beside this repository:

```bash
git clone https://github.com/kestasjk/webDiplomacy ../webDiplomacy
docker compose up
```

The first run takes a while: it installs the database, builds the game board, builds the policy network's image
and downloads a few GB of language model. After that it starts in seconds. When everything is up it prints:

```
  webDiplomacy is up:  http://localhost:43000
  Log on as  player / diplomacy, or just open
    http://localhost:43000/botgamecreate.php?loginuser=player&loginpass=diplomacy
```

On **Create a new game against bots**, pick Classic and your country and leave Full-press selected; the other six
countries are diplobot bots. Write to them in the press panel. A turn moves on as soon as everyone is ready.

- **Coach:** http://localhost:43100
- **Watch the bots:** `docker compose logs -f bots`
- **Stop:** `docker compose stop`. **Don't use `down`**: webDiplomacy keeps its database inside its container, so
  removing the containers deletes every game.

Everything runs locally. The bots and the coach use the local model by default; Claude can be swapped in per
country, per bot or for the coach (see [Configuration](docs/configuration.md#language-models)).

### The coach

The coach is a bot with `persona = "coach"` on your own account, so it sees exactly what you see: the board, last
turn's results, your messages and the orders you've saved. It adds the bots' own planning from your side of the
board: the policy network's orders for your units, and its prediction for every other power. Ask it what to order,
whether your saved orders have a mistake, who seems to be lying, or to draft a message. It never submits orders or
sends messages itself.

## More

- [docs/how-it-works.md](docs/how-it-works.md): legal-order generation, negotiation, the constrained policy
  network, goals, memory, validation and known limits
- [docs/configuration.md](docs/configuration.md): settings, personas, commands, running without docker, and
  playing on any webDiplomacy server

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest                     # unit tests: rules, planners, translation, negotiation, memory
DIPLOBOT_POLICY_URL=http://localhost:8765 .venv/bin/python -m pytest tests/test_policy_live.py   # the real network
.venv/bin/python -m diplobot check --game N    # every generated order checked against a live server
```

Python 3.11+. The bots need only `requests`; the policy service has its own image (`policy/Dockerfile`).

## Credits and licensing

Copyright © 2026 mtnowl. All rights reserved. The code is published to be read; no license is granted to copy or
reuse it.

diplobot builds on:

- **[diplomacy_cicero](https://github.com/facebookresearch/diplomacy_cicero)** (Meta AI): the Diplodocus policy
  network, its model code and the dipcc engine. The code is MIT-licensed; the **model weights are licensed
  CC-BY-NC 4.0 (non-commercial use only)**. Neither is included in this repository: `policy/Dockerfile` downloads
  them when the image is built.
- **[webDiplomacy](https://github.com/kestasjk/webDiplomacy)** (AGPL-3.0): the game server. It is not included
  either; it runs from its own checkout. `tools/wd_init.php` and `tools/wd_local.php` are small setup scripts that
  run inside its container for a local install.
- **[Ollama](https://ollama.com)** and the Qwen 2.5 models for local language-model inference.

Diplomacy is a trademark of Hasbro. This is an independent hobby project, not affiliated with Hasbro, Meta or
webDiplomacy.
