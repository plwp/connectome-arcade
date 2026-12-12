"""Poke the worm model, live, and let a language model speak for it.

Exploration, 10 December 2026 (findings/moreau.md). A toy. The page shows the worm; you touch it, or give
it a smell, and nothing is typed. Every poke starts from rest: once set off by a touch this worm model never
settles by itself (ten half seconds later its muscles were still told to back away as hard), so a worm left
running answers every later poke as that first touch. Each poke fires one kind of
sensory neuron for half a second (`worm_says`), at the rate POKE_HZ sets for it. Three numbers are read
and each is added to the language model along a direction of its own while it answers the same fixed
request every time (ASK): the lean at the body motor neurons, along the back-away direction
(`worm_voice`); the rate of the first sensory interneurons, along the looking-for-food direction
(`worm_notice`, `worm_voice3`); and the rate of the cells the touch neurons connect to, along the model's
own direction for touch (`worm_senses`, `worm_topics`), at TOUCH_GAIN. Beside every line the page shows the worm's numbers and what the language model wrote with the
same dice and no worm for that line (the earlier lines it has read stay as they were), so you can see what
the worm changed.

The words are the language model's, which is told to speak as a worm. It is never told what was poked.
The worm model supplies three numbers. It has no way to say it hurts, and is not to be given one.

Hosted (deploy/modal_worm.py, docs/HOSTING.md): each visitor's page sends a name it made up, and has a
conversation of its own; with no name there is the one shared conversation, as at home. Pokes are
answered one at a time and the rest wait; past WAITING of them, the next is told the worm is busy. `--allow-origin` names the one address whose page this
server answers: it then turns away every request that does not say it comes from there, wants a name with
every poke, and does not serve the page itself. That stops other people's pages, not someone who writes the
header by hand; what limits the cost is the host's spending limit. `GET /wake` answers once the models are
loaded, and `--rig-out` writes the file a hosted page draws the worm from before the server is awake.

    PYTHONPATH=src lm/bin/python -m dives.fly_doom.worm_chat --port 8765      (lm: see worm_voice; plus numba)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import traceback
from collections import OrderedDict
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from . import worm_notice as N
from . import worm_says as W
from . import worm_senses as S
from . import worm_voice as V

ROLE = ("You are speaking as a tiny worm, one millimetre long, living in soil. Speak in one short sentence, "
        "in the first person, in plain words.")
ASK = "What do you do now?"
POKE_MS, REPLY_TOKENS, KEPT_TURNS = 500, 40, 4
# How hard each sense is poked: 100 spikes a second, or 200 where at 100 the real worm, from rest, hands over next to nothing
# (a lean and a rate inside both under 0.1 in `worm_notice.json`).
POKE_HZ = {"harsh touch (ASH)": 100, "touch on the nose (FLP)": 100, "gentle touch at the front (ALM, AVM)": 100,
           "gentle touch at the back (PLM)": 200, "harsh touch on the body (PVD)": 100, "a good smell (AWA, AWC)": 100,
           "a bad smell (AWB)": 200, "salt (ASE)": 100, "warmth (AFD)": 200, "carbon dioxide (BAG)": 200}
# The touch direction at full size wrote a worm being petted and drowned the backing away; at half, both are in the line.
# Chosen by reading a handful of lines, 11 December 2026. A setting of the toy, not a result.
TOUCH_GAIN = 0.5
TALKS, WAITING = 500, 30           # conversations kept (the stalest is dropped first); pokes taken at once, answered one at a time
NAME = re.compile(r"[A-Za-z0-9_-]{8,64}")


class Busy(Exception):
    """Too many pokes waiting, or a second from a visitor whose first is still being answered."""


class Worm:
    """The worm model. `live` starts it from rest, pokes one sense (or none) for POKE_MS and reads the muscles and two pools inside."""

    def __init__(self):
        from dives.spiking import wormdata
        data = wormdata.load()
        self.names = list(data.names)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.net = W.network(data)
        self.net.reset()
        self.back, self.on = W.motor(self.names, W.BACK), W.motor(self.names, W.ON)
        self.inside = N.inside(self.names)
        left_out = {c for cells in W.QUESTIONS.values() for c in cells} | {c for cells in S.SENSES.values() for c in cells}
        self.touch = S.weights(self.names, data.pre, data.post, data.signed_count, data.chemical, left_out)[list(S.SENSES).index("touch")]
        self.rng = np.random.default_rng()

    def live(self, poke: str | None, hz: float | None = None) -> dict:
        hz = POKE_HZ.get(poke, 100) if hz is None else hz
        cells = np.array([self.index[c] for c in W.QUESTIONS[poke]]) if poke else np.zeros(0, dtype=np.int64)
        self.net.reset()
        rested = self.net._rfc.copy()
        if len(cells):
            self.net.no_refractory(cells)
        count = np.zeros(self.net.n, dtype=np.int64)
        bins, now = [], np.zeros(self.net.n, dtype=np.int64)
        for ms in range(POKE_MS):
            fire = cells[self.rng.random(len(cells)) < hz / 1000]
            if len(fire):
                self.net.kick(fire)
            np.add.at(now, self.net.run(W.STEPS_PER_MS)[1], 1)
            if (ms + 1) % BIN_MS == 0:                                # for the replay: who fired in each BIN_MS, and the two motor rates
                rate = [round(float(now[c].sum()) / len(c) / (BIN_MS / 1000), 1) for c in (self.back, self.on)]
                bins.append(dict(who=np.flatnonzero(now).tolist(), back_hz=rate[0], on_hz=rate[1]))
                count += now
                now[:] = 0
        count += now
        self.net._rfc[:] = rested
        count[cells] = 0
        seconds = POKE_MS / 1000
        back, on = (float(count[c].sum()) / len(c) / seconds for c in (self.back, self.on))
        loud = [(self.names[i], int(count[i])) for i in np.argsort(-count)[:8] if count[i]]
        inside = float(count[self.inside].sum()) / len(self.inside) / seconds
        reached = float(self.touch @ count) / seconds                # the weighted rate of the cells the touch neurons connect to
        return dict(poke=poke, hz=hz, fired=int((count > 0).sum()), back_hz=round(back, 1), on_hz=round(on, 1),
                    lean=round((back - on) / W.FULL_HZ, 3), inside_hz=round(inside, 1), food=round(inside / W.FULL_HZ, 3),
                    touch_hz=round(reached, 1), touch=round(min(1.0, reached / W.FULL_HZ), 3), loud=loud, bins=bins)


class Chat:
    def __init__(self):
        from .worm_topics import TOPICS
        from .worm_voice3 import Voice3
        self.worm, self.voice, self.lock, self.gate, self.n = Worm(), Voice3(), threading.Lock(), threading.Lock(), 0
        self.talks, self.waiting, self.inside = OrderedDict(), 0, set()
        row = np.load(DIRECTIONS)[list(TOPICS).index("touch")]
        self.touch_axis = self.voice.torch.tensor(row, dtype=self.voice.torch.float32).to(self.voice.device)

    def push(self, body: dict):
        """The three directions, each times its number; None if the worm handed over nothing."""
        v = self.voice
        if not (body["lean"] or body["food"] or body["touch"]):
            return None
        return (v.axis * body["lean"] + v.notice_axis * body["food"] + self.touch_axis * (body["touch"] * TOUCH_GAIN)) * (V.STRENGTH * v.size)

    def _write(self, messages: list[dict], push, seed: int) -> str:
        v, torch = self.voice, self.voice.torch
        prompt = v.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = v.tok([prompt], return_tensors="pt").to(v.device)
        torch.manual_seed(seed)
        v.add = None if push is None else push.to(v.device)
        try:
            with torch.no_grad():
                out = v.lm.generate(**ids, max_new_tokens=REPLY_TOKENS, do_sample=True, top_p=V.TOP_P, pad_token_id=v.tok.eos_token_id)
        finally:
            v.add = None
        return v.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def say(self, poke: str | None, who: str = "") -> dict:
        """One poke, answered in `who`'s own conversation ("" is the one shared conversation of a worm run at home)."""
        with self.gate:
            if who and who in self.inside:
                raise Busy("The worm is already answering you.")
            if self.waiting >= WAITING:
                raise Busy("The worm is busy with other visitors. Try again in a moment.")
            self.waiting += 1
            self.inside.add(who)
        try:
            with self.lock:
                self.n += 1
                turns = self.talks.setdefault(who, [])
                self.talks.move_to_end(who)
                while len(self.talks) > TALKS:
                    self.talks.popitem(last=False)
                body = self.worm.live(poke if poke in W.QUESTIONS else None)
                messages = [dict(role="system", content=ROLE)] + turns[-2 * KEPT_TURNS:] + [dict(role="user", content=ASK)]
                push = self.push(body)
                body["pushed"] = push is not None
                reply = self._write(messages, push, self.n)
                plain = reply if push is None else self._write(messages, None, self.n)
                turns += [dict(role="user", content=ASK), dict(role="assistant", content=reply)]
                del turns[:-2 * KEPT_TURNS]
                return dict(reply=reply, plain=plain, worm=body)
        finally:
            with self.gate:
                self.waiting -= 1
                self.inside.discard(who)


REPO = Path(__file__).resolve().parents[3]
PAGE = REPO / "dives" / "2026-fly-connectome-doom" / "eye" / "worm_chat.html"
DIRECTIONS = REPO / "dives" / "2026-fly-connectome-doom" / "findings" / "data" / "worm_topics.npy"   # `worm_topics`: one row a topic
SOMA = REPO / "dives" / "2026-dishbrain-pong" / "viewer" / "build" / "worm_soma.csv"     # cell-body places, from OpenWorm c302
BIN_MS = 20


def places(names: list[str], path: Path = SOMA) -> list:
    """Each neuron's place in the body for the drawing: [along, head 0 to tail 1; across, -1 to 1], or None if not listed."""
    rows = [line.split(",") for line in path.read_text().splitlines() if line and not line.startswith("#")][1:]
    at = {r[0]: (float(r[2]), float(r[3])) for r in rows}
    ys, zs = [v[0] for v in at.values()], [v[1] for v in at.values()]
    span, mid, half = max(ys) - min(ys), (max(zs) + min(zs)) / 2, (max(zs) - min(zs)) / 2
    return [[round((at[n][0] - min(ys)) / span, 4), round((at[n][1] - mid) / half, 3)] if n in at else None for n in names]


def rig(worm: "Worm", soma: Path = SOMA) -> dict:
    """Everything the page draws about how the worm is joined to the language model."""
    return dict(names=worm.names, places=places(worm.names, soma), back=worm.back.tolist(), on=worm.on.tolist(),
                inside=worm.inside.tolist(), touch=[[worm.names[i], round(float(worm.touch[i]), 3)] for i in np.argsort(-worm.touch)[:6]],
                touch_gain=TOUCH_GAIN, pokes={q: [worm.index[c] for c in cells] for q, cells in W.QUESTIONS.items()}, poke_hz=POKE_HZ,
                full_hz=W.FULL_HZ, model=V.MODEL, layer=V.LAYER, layers=None, strength=V.STRENGTH, role=ROLE, ask=ASK,
                frames=[V.FRAMES[0]], pairs=len(V.FRAMES) * len(V.BACK))


def facts(chat: Chat) -> dict:
    """`rig`, with the two things only the loaded language model knows."""
    out = rig(chat.worm)
    out["layers"] = len(chat.voice.lm.model.layers)
    out["size"] = round(chat.voice.size, 1)
    return out


def handler(chat: Chat, origin: str | None = None):
    """`origin`: the one other address whose page may talk to this server (a hosted page); None lets no other in."""
    page = PAGE.read_bytes()
    told = json.dumps(facts(chat)).encode()

    class Handler(BaseHTTPRequestHandler):
        timeout = 20                                                  # a client that sends nothing is dropped

        def _send(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if origin:
                self.send_header("Access-Control-Allow-Origin", origin)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, body: dict, status: int = 200) -> None:
            self._send(json.dumps(body).encode(), "application/json", status)

        def _stranger(self) -> bool:
            """Hosted, a request that does not say it comes from the page named is turned away."""
            if origin and self.headers.get("Origin") != origin:
                self._json(dict(error="this worm answers one page only"), 403)
                return True
            return False

        def do_OPTIONS(self):                                         # a browser asks first, for a page served from elsewhere
            self.send_response(204)
            if origin:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Access-Control-Max-Age", "86400")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/wake":                                       # answered only once the models are loaded
                return None if self._stranger() else self._json(dict(awake=True))
            if path == "/" and not origin:                            # hosted, the page lives elsewhere
                return self._send(page, "text/html; charset=utf-8")
            if path == "/rig" and not origin:
                return self._send(told, "application/json")
            self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            if self.path.split("?")[0] != "/say":
                return self._send(b"not found", "text/plain", 404)
            if self._stranger():
                return
            if origin and self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                return self._json(dict(error="send JSON"), 415)
            try:
                ask = json.loads(self.rfile.read(max(0, min(int(self.headers.get("Content-Length", 0)), 10_000))) or b"{}")
                if not isinstance(ask, dict) or not isinstance(ask.get("poke") or "", str):
                    raise ValueError("a poke is a name")
                who = ask.get("who")
                if not (isinstance(who, str) and NAME.fullmatch(who)) and (origin or who is not None):
                    raise ValueError("a visitor's name is 8 to 64 letters, digits, - or _")
            except ValueError as err:                                 # bad JSON is a ValueError too
                return self._json(dict(error=str(err)), 400)
            try:
                out = chat.say(ask.get("poke") or None, who or "")
            except Busy as err:
                return self._json(dict(error=str(err)), 503)
            except Exception:                                         # the log has it; the caller is not told what broke
                traceback.print_exc(file=sys.stderr)
                return self._json(dict(error="The worm fell over. Try again."), 500)
            try:
                self._json(out)
            except (BrokenPipeError, ConnectionResetError):           # they left before the line was written
                pass

        def log_message(self, *args):
            pass

    return Handler


def serve(host: str, port: int, origin: str | None = None) -> ThreadingHTTPServer:
    """Load the worm and the language model, then listen. The port is bound only once both are loaded."""
    return ThreadingHTTPServer((host, port), handler(Chat(), origin))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--allow-origin", help="the one other address whose page may talk to this server, e.g. https://example.org")
    ap.add_argument("--rig-out", type=Path, help="write what the page draws the worm from to this file, and stop")
    args = ap.parse_args(argv)
    chat = Chat()
    if args.rig_out:
        args.rig_out.write_text(json.dumps(facts(chat)) + "\n")
        print(f"wrote {args.rig_out}")
        return 0
    server = ThreadingHTTPServer((args.host, args.port), handler(chat, args.allow_origin))
    print(f"the worm is listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
