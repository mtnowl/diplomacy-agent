"""The policy service: Meta's no-press Diplodocus policy network behind a small HTTP API.

It runs in its own image (policy/Dockerfile: Python 3.8, PyTorch 1.7.1 on CPU, the dipcc engine from
facebookresearch/diplomacy_cicero), because that code doesn't run on the Python the bots use.

    GET  /health   -> {"ok": true, "model": "..."}
    POST /plan     {"game": <dipcc game JSON>, "power": "FRANCE",
                    "allowed": ["A PAR - BUR", "A PAR H", ...],   every order our units may be given
                    "samples": 8, "temperature": 0.5, "top_p": 0.95,
                    "seed": 123}                        optional: makes the sampling repeatable
                -> {"samples": [{"orders": [...], "logprob": -1.2}, ...],   distinct, most likely first
                    "others": {"GERMANY": [...], ...},  what the network expects everyone else to play
                    "ms": 14}
                or 400 {"error": "..."} if it can't (e.g. a unit has no allowed order the network can express)

The bot decides what each unit may do: its legal orders (as the webDiplomacy server checks them), minus what its
agreements rule out, or only the order it promised. Everything else is deleted from the network's candidate list
for that unit before it decodes, so the network only ever chooses orders the bot can submit, and, since it picks
one unit's order at a time, plays the rest of our units around a forced one: force A PAR - PIC and A MAR moves to
Burgundy instead of supporting Paris there.
"""
import json
import logging
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from fairdiplomacy import pydipcc
from fairdiplomacy.agents.base_strategy_model_wrapper import BaseStrategyModelWrapper
from fairdiplomacy.models.consts import POWERS
from fairdiplomacy.models.state_space import get_order_vocabulary

log = logging.getLogger("policy")

MODEL = os.environ.get("POLICY_MODEL", "/models/diplodocus_high_rl_policy.ckpt")
torch.set_num_threads(int(os.environ.get("POLICY_THREADS", "4")))

VOCAB = get_order_vocabulary()
ORDER_ID = {o: i for i, o in enumerate(VOCAB)}


def _strip_coasts(order):
    return " ".join(w.split("/")[0] for w in order.split())


class PlanError(Exception):
    pass


def disallowed_orders(game, power, allowed):
    """The network's candidates for our units that aren't in `allowed`. Supports and convoys compare without coasts
    (dipcc may name a supported fleet's coast where webDiplomacy doesn't); moves, retreats and builds exactly."""
    exact = set(allowed)
    loose = {_strip_coasts(a) for a in allowed if len(a.split()) > 2 and a.split()[2] in ("S", "C")}
    possible = game.get_all_possible_orders()
    ban = set()
    for loc in game.get_orderable_locations().get(power, []):
        # dipcc lists some orders (long convoys) the network has no word for; it can't choose those anyway
        cands = [c for c in possible.get(loc, []) if c in ORDER_ID]
        keep = [c for c in cands if c in exact or (c.split()[2] in ("S", "C") and _strip_coasts(c) in loose)]
        if not keep:
            raise PlanError(f"none of the allowed orders for {loc} is one the network can play "
                            f"(allowed: {sorted(a for a in exact if a.split()[1].split('/')[0] == loc.split('/')[0])}; "
                            f"network: {sorted(cands)[:12]})")
        ban.update(c for c in cands if c not in keep)
    return ban


def restrict(batch, ban_ids):
    """Delete banned orders from the encoded candidate lists, compacting each row. (disallowed_orders has checked
    every unit keeps at least one; a row is never emptied regardless.)"""
    if not ban_ids:
        return
    cands = batch["x_possible_actions"]  # [B, 7, S, 469] global order ids, -1 = no candidate
    banned = torch.zeros(len(VOCAB) + 1, dtype=torch.bool)
    banned[list(ban_ids)] = True
    flat = cands.view(-1, cands.shape[-1])
    for row in range(flat.shape[0]):
        vals = flat[row]
        valid = vals != -1
        if not bool(valid.any()):
            continue
        keep = valid & ~banned[vals.clamp_min(0).long()]
        if bool(keep.any()) and int(keep.sum()) < int(valid.sum()):
            kept = vals[keep]
            flat[row] = -1
            flat[row, : len(kept)] = kept


class Policy:
    def __init__(self, path):
        t = time.time()
        self.wrapper = BaseStrategyModelWrapper(path, device="cpu")
        self.name = os.path.basename(path)
        self.lock = threading.Lock()
        log.info("loaded %s in %.1fs", path, time.time() - t)

    def plan(self, req):
        t = time.time()
        game = pydipcc.Game.from_json(json.dumps(req["game"]))
        power = req["power"]
        n = max(1, min(int(req.get("samples", 8)), 64))
        temperature = float(req.get("temperature", 0.5))
        top_p = float(req.get("top_p", 0.95))
        ban = disallowed_orders(game, power, req.get("allowed") or [])
        w = self.wrapper
        with self.lock, torch.no_grad():
            if req.get("seed") is not None:
                torch.manual_seed(int(req["seed"]))     # same request, same seed: same answer
            batch = w.feature_encoder.encode_inputs([game], w.get_policy_input_version())
            restrict(batch, {ORDER_ID[o] for o in ban})
            batch = w.add_stuff_to_datafields(batch, has_press=False, agent_power=None)
            actions, logprobs = w.forward_policy_from_datafields(
                batch, temperature=temperature, top_p=top_p, batch_repeat_interleave=n)
        me = POWERS.index(power)
        seen, samples = set(), []
        for i, action in enumerate(actions):
            key = tuple(sorted(action[me]))
            if key in seen:
                continue
            seen.add(key)
            samples.append({"orders": list(action[me]), "logprob": float(logprobs[i][me])})
        samples.sort(key=lambda s: -s["logprob"])
        others = {p: list(actions[0][i]) for i, p in enumerate(POWERS) if p != power}
        return {"samples": samples, "others": others, "phase": game.get_current_phase(),
                "ms": int((time.time() - t) * 1000)}


POLICY = None


class Handler(BaseHTTPRequestHandler):
    def _reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._reply(200, {"ok": True, "model": POLICY.name})
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/plan":
            return self._reply(404, {"error": "not found"})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            self._reply(200, POLICY.plan(req))
        except PlanError as exc:
            log.warning("can't plan: %s", exc)
            self._reply(400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - report it to the bot, which reports it in its log
            log.exception("bad request")
            self._reply(400, {"error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, fmt, *args):
        log.debug(fmt, *args)


def main():
    global POLICY
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for name in ("fairdiplomacy", "heyhi", "parlai"):
        logging.getLogger(name).setLevel(logging.ERROR)
    POLICY = Policy(MODEL)
    port = int(os.environ.get("POLICY_PORT", "8765"))
    log.info("listening on :%d", port)
    # As a container's main process Python ignores SIGTERM, so `docker compose stop` would wait 10 s and kill it
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
