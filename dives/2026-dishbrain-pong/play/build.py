"""Build the page on which a person plays Pong against the worm model, live in the browser.

    uv run --extra fly python dives/2026-dishbrain-pong/play/build.py

Writes `index.html` beside this file: the template, the engine (`engine.js`) and the worm inside one page.
The worm is the one wired by its head sensors (`dv_fast`, README amendment A2), twice: as wired, and with
the connections it had after its twenty-minute session on seed 9700 under the paper's feedback (the session
the replay viewer shows). Nothing learns on the page.
"""

from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 9700


def _viewer():
    spec = importlib.util.spec_from_file_location("pong_make_data", HERE.parent / "viewer" / "build" / "make_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def variant():
    from dives.pong import explore_rounds
    return next(v for v in explore_rounds.confirm() if v.name == "dv_fast")


def practised(seed: int = SEED):
    """The worm's connections after one full session under the paper's feedback, and the session's row."""
    from dives.pong import explore as X
    kept, original = {}, X.wire

    def wire(*a, **k):
        kept["wired"] = original(*a, **k)
        return kept["wired"]

    X.wire = wire
    try:
        row = X.play(variant(), "stim", seed, listen=X.CONFIRM_LISTEN)
    finally:
        X.wire = original
    return kept["wired"].net.w.copy(), row


def pack(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


def wiring() -> dict:
    """The worm as the page needs it, with the connections as wired: quick, no session played."""
    from dives.pong import explore as X
    from dives.pong.session import CONDITIONS
    from dives.spiking import wormdata
    names = wormdata.load().names
    w = X.wire(variant(), 0, False, CONDITIONS["frozen"])
    net = w.net
    V = _viewer()
    along, across = V.worm_body(names)
    return dict(
        body=dict(rows=V.ROWS, slender=V.SLENDER, s=[round(float(v), 4) for v in along],
                  across=[round(float(v), 3) for v in across], junctions=V.junctions(names)),
        n=net.n, names=names, indptr=net._indptr.tolist(), post=net._post.tolist(), w=dict(wired=pack(net.w)),
        c=pack(net._c), delay=int(net._delay), refractory=int(net._rfc.max()), kick=float(net.p.kick),
        roles=dict(sites=[s.tolist() for s in w.sites], up=w.up.tolist(), down=w.down.tolist()))


def data(seed: int = SEED) -> dict:
    d = wiring()
    after, row = practised(seed)
    d["w"]["practised"] = pack(after)
    d["practice"] = dict(seed=seed, hits=row["hits"], misses=row["misses"], minutes=row["tics"] // 6000)
    d["trial"] = trial(d)
    return d


TRIAL = """
const W = require(process.argv[1]), d = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const f32 = t => new Float32Array(Uint8Array.from(Buffer.from(t, 'base64')).buffer);
const out = {};
for (const kind of ['wired', 'practised']) {
  let seed = 1; const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const net = new W.Net({n: d.n, indptr: d.indptr, post: d.post, w: f32(d.w[kind]), c: f32(d.c), delay: d.delay, refractory: d.refractory, kick: d.kick});
  const m = new W.Match(net, d.roles, {human: 60, pause: 100, spin: 1, serveTo: 'loser', serve: () => (rnd() * 2 - 1) * W.G.SERVE_DY});
  let hits = 0, misses = 0;
  for (let t = 0; t < 60000; t++) { const e = m.tic(m.game.y - 30 + 25 * Math.sin(t / 37)).event; if (e === 'hit') hits++; if (e === 'miss') misses++; }
  out[kind] = {hits: hits, misses: misses, lost: m.game.score.worm};
}
console.log(JSON.stringify(out));
"""


def trial(d: dict) -> dict:
    """Ten minutes of the page's game for each worm against a quarter-size paddle that follows the ball, never
    quite centred on it (so its returns are bent), with serves from a fixed list: the engine itself, run by node."""
    import shutil
    import subprocess
    done = subprocess.run([shutil.which("node"), "-e", TRIAL, str(HERE / "engine.js")], input=json.dumps(d), capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def main() -> int:
    page = (HERE / "template.html").read_text()
    page = page.replace("/*ENGINE*/", (HERE / "engine.js").read_text()).replace("/*DATA*/null", json.dumps(data(), separators=(",", ":")))
    (HERE / "index.html").write_text(page)
    print("index.html", (HERE / "index.html").stat().st_size // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
