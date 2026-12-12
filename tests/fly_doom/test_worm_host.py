"""The talking worm as a hosted page: each visitor has their own conversation, a crowd waits and past thirty is told the worm is busy, the page may be served from somewhere else, and the server can be woken before it is poked."""

import ast
import json
import re
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("numba")
from dives.fly_doom import worm_chat as C  # noqa: E402
from dives.fly_doom import worm_says as W  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
POKE = "touch on the nose (FLP)"


class _Worm:
    names = ["FLPL", "FLPR", "VA1"]

    def live(self, poke, hz=None):
        return dict(poke=poke, lean=0.5, food=0.0, touch=0.0, bins=[])


def _chat(write=None):
    chat = C.Chat.__new__(C.Chat)
    chat.worm, chat.lock, chat.gate, chat.n = _Worm(), threading.Lock(), threading.Lock(), 0
    chat.talks, chat.waiting, chat.inside = C.OrderedDict(), 0, set()
    chat.seen = []
    chat.push = lambda body: "push"

    def _write(messages, push, seed):
        chat.seen.append([m["content"] for m in messages if m["role"] == "assistant"])
        return f"line {len(chat.seen)}"
    chat._write = write or _write
    return chat


def test_each_visitor_has_a_conversation_of_their_own():
    chat = _chat()
    first = chat.say(POKE, "visitor-a")["reply"]
    chat.say(POKE, "visitor-b")
    assert chat.seen[2] == [] and chat.seen[3] == []            # b's two lines (with and without the worm) have read none of a's
    chat.say(POKE, "visitor-a")
    assert chat.seen[4] == [first]                              # a's next line has read a's first
    assert chat.say(POKE)["reply"] and list(chat.talks) == ["visitor-b", "visitor-a", ""]     # no name: the one shared conversation, as before


def test_only_so_many_conversations_are_kept_and_the_stalest_goes_first(monkeypatch):
    monkeypatch.setattr(C, "TALKS", 2)
    chat = _chat()
    for who in ("visitor-a", "visitor-b", "visitor-a", "visitor-c"):
        chat.say(POKE, who)
    assert list(chat.talks) == ["visitor-a", "visitor-c"]


def test_a_crowd_waits_and_every_one_of_them_is_answered_one_at_a_time(monkeypatch):
    monkeypatch.setattr(C, "WAITING", 12)
    started, release = threading.Event(), threading.Event()

    at_once = []

    def slow(messages, push, seed):
        at_once.append(len(writing) + 1)
        writing.add(threading.get_ident())
        started.set()
        release.wait(5)
        writing.discard(threading.get_ident())
        return "line"
    writing = set()
    chat = _chat(slow)
    out, crowd = {}, [f"visitor-{k}" for k in range(12)]
    threads = [threading.Thread(target=lambda who=who: out.setdefault(who, chat.say(POKE, who))) for who in crowd]
    threads[0].start()
    assert started.wait(5)
    with pytest.raises(C.Busy, match="already"):
        chat.say(POKE, crowd[0])                                # only this: the same visitor, while their first poke is being answered
    for t in threads[1:]:
        t.start()
    for _ in range(500):
        if len(chat.inside) == len(crowd):                      # all twelve are in, eleven of them waiting
            break
        threading.Event().wait(0.01)
    assert len(chat.inside) == len(crowd) == chat.waiting
    with pytest.raises(C.Busy, match="busy"):
        chat.say(POKE, "visitor-late")                          # the places are full: one more is told so, at once
    release.set()
    for t in threads:
        t.join(10)
    assert sorted(out) == sorted(crowd) and all(o["reply"] == "line" for o in out.values()) and not chat.inside
    assert max(at_once) == 1 and chat.waiting == 0              # never two lines written at once
    assert chat.say(POKE, "visitor-late")["reply"] == "line"    # and afterwards there is room
    assert C.WAITING == 12 and "WAITING = 500, 30" in Path(C.__file__).read_text()      # thirty, as shipped


def test_a_second_poke_from_a_visitor_still_being_answered_is_told_so_over_the_wire():
    started, release = threading.Event(), threading.Event()

    def slow(messages, push, seed):
        started.set()
        release.wait(5)
        return "line"
    server, url = _serve(_chat(slow))
    try:
        first = threading.Thread(target=lambda: _call(url + "/say", dict(poke=POKE, who="visitor-a1")))
        first.start()
        assert started.wait(5)
        status, _, body = _call(url + "/say", dict(poke=POKE, who="visitor-a1"))
        assert status == 503 and "already" in json.loads(body)["error"]
        C.WAITING, kept = 1, C.WAITING
        try:
            status, _, body = _call(url + "/say", dict(poke=POKE, who="visitor-b2"))
        finally:
            C.WAITING = kept
        assert status == 503 and "busy" in json.loads(body)["error"]
        release.set()
        first.join(10)
    finally:
        release.set()
        server.shutdown()


def _serve(chat, origin=None):
    chat.voice = type("V", (), {"lm": type("L", (), {"model": type("M", (), {"layers": [0] * 3})()})(), "size": 1.0})()
    old = C.rig
    C.rig = lambda worm: dict(names=worm.names)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), C.handler(chat, origin))
    finally:
        C.rig = old
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _call(url, body=None, method=None, headers=None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_the_server_can_be_woken_and_takes_a_visitors_name():
    chat = _chat()
    server, url = _serve(chat)
    try:
        assert _call(url + "/wake")[::2] == (200, b'{"awake": true}')
        status, _, body = _call(url + "/say", dict(poke=POKE, who="visitor-a1"))
        assert status == 200 and json.loads(body)["reply"] == "line 1" and list(chat.talks) == ["visitor-a1"]
        assert _call(url + "/wake?x=1")[0] == 200
        for bad in ("short", "has spaces in it", "x" * 65, 7):
            assert _call(url + "/say", dict(poke=POKE, who=bad))[0] == 400           # a name is 8 to 64 letters, digits, - or _
        assert list(chat.talks) == ["visitor-a1"]
    finally:
        server.shutdown()


HOME = {"Origin": "https://example.org"}


def test_a_hosted_server_answers_the_one_page_named_and_nobody_elses():
    chat = _chat()
    server, url = _serve(chat, "https://example.org")
    try:
        status, headers, _ = _call(url + "/say", method="OPTIONS", headers=HOME)
        assert status == 204 and headers["Access-Control-Allow-Origin"] == "https://example.org"
        assert "POST" in headers["Access-Control-Allow-Methods"] and "Content-Type" in headers["Access-Control-Allow-Headers"]
        status, headers, body = _call(url + "/wake?again=1", headers=HOME)        # whatever is after the ? is not the path
        assert (status, body) == (200, b'{"awake": true}') and headers["Access-Control-Allow-Origin"] == "https://example.org"
        assert headers["Cache-Control"] == "no-store"
        status, headers, _ = _call(url + "/say", dict(poke=POKE, who="visitor-a1"), headers=HOME)
        assert status == 200 and headers["Access-Control-Allow-Origin"] == "https://example.org"
        for other in ({"Origin": "https://evil.example"}, {}):                    # another site's page, or no page at all
            assert _call(url + "/say", dict(poke=POKE, who="visitor-b2"), headers=other)[0] == 403
            assert _call(url + "/wake", headers=other)[0] == 403
        assert _call(url + "/say", dict(poke=POKE, who="visitor-b2"), headers={**HOME, "Content-Type": "text/plain"})[0] == 415
        assert _call(url + "/say", dict(poke=POKE), headers=HOME)[0] == 400       # hosted, every visitor has a name: strangers share nothing
        assert _call(url + "/say", dict(poke=POKE, who=None), headers=HOME)[0] == 400
        assert list(chat.talks) == ["visitor-a1"]
        assert _call(url + "/", headers=HOME)[0] == 404 and _call(url + "/rig", headers=HOME)[0] == 404     # the page lives elsewhere
    finally:
        server.shutdown()
    server, url = _serve(_chat())
    try:
        headers = _call(url + "/wake")[1]
        assert "Access-Control-Allow-Origin" not in headers                       # run at home, it lets nobody else's page in
        assert _call(url + "/")[0] == 200 and _call(url + "/rig")[0] == 200 and _call(url + "/say", dict(poke=POKE))[0] == 200
    finally:
        server.shutdown()


def test_a_bad_request_is_the_callers_fault_and_a_fall_inside_says_nothing_of_itself():
    def falls(messages, push, seed):
        raise RuntimeError("/root/secret/path went wrong")
    server, url = _serve(_chat(falls))
    try:
        req = urllib.request.Request(url + "/say", data=b"{not json", headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req, timeout=10)
        assert err.value.code == 400
        assert _call(url + "/say", ["a", "list"])[0] == 400 and _call(url + "/say", dict(poke=7))[0] == 400
        status, _, body = _call(url + "/say", dict(poke=POKE))
        assert status == 500 and json.loads(body) == dict(error="The worm fell over. Try again.")
    finally:
        server.shutdown()


def test_what_the_language_model_writes_is_shown_as_written_with_the_same_dice_both_ways():
    """Nothing the language model writes is filtered. The limit is on the worm: no poke and no number of his stands for pain."""
    seeds = []

    def write(messages, push, seed):
        seeds.append(seed)
        return "It hurts when I am touched."
    chat = _chat(write)
    out = chat.say(POKE, "visitor-a")
    assert out == dict(reply="It hurts when I am touched.", plain="It hurts when I am touched.", worm=out["worm"])
    assert len(seeds) == 2 and seeds[0] == seeds[1]                 # with the worm and without: the same dice
    assert chat.talks["visitor-a"][-1]["content"] == "It hurts when I am touched."
    assert not hasattr(C, "HURTS")


def test_the_rig_kept_beside_the_page_is_this_worm_and_this_ask():
    """A hosted page draws the worm from this file before the server is awake. It is written by `worm_chat --rig-out`."""
    rig = json.loads((C.PAGE.parent / "worm_rig.json").read_text())
    assert len(rig["names"]) == 299 and set(rig["pokes"]) == set(W.QUESTIONS) and rig["poke_hz"] == C.POKE_HZ
    assert (rig["role"], rig["ask"], rig["touch_gain"], rig["full_hz"]) == (C.ROLE, C.ASK, C.TOUCH_GAIN, W.FULL_HZ)
    assert rig["layers"] > rig["layer"] >= 0 and rig["size"] > 0 and len(rig["places"]) == 299


def test_the_page_wakes_a_hosted_worm_when_someone_moves_and_says_first_what_it_is():
    page = C.PAGE.read_text()
    assert '<meta name="worm-api" content="">' in page                       # empty: the page talks to the server it came from
    assert 'fetch(API+"say"' in page and 'fetch(API?"worm_rig.json":"rig")' in page and 'fetch(API+"wake")' in page
    signs = page[page.index("const SIGNS="):]
    signs = signs[:signs.index("]") + 1]
    assert signs == 'const SIGNS=["pointermove","pointerdown","keydown","touchstart"]'     # not scroll: a page scrolls with nobody there
    assert "if(API)" in page and 'sessionStorage' in page and "who:WHO" in page and "STALE_MS" in page and "res.status===503" in page
    assert "drawn again" not in page and "withheld" not in page               # nothing the language model writes is held back
    waking = page[page.index('id="waking"'):]
    waking = waking[:waking.index("</div>")]
    assert "not a report of what he feels" in waking and "about" in waking and "asleep" in page
    assert not re.search(r"\b(pain|painful|hurt|hurts|suffer|suffering|agony)\b", page.lower())


def test_the_modal_app_is_one_small_gpu_that_goes_to_sleep_and_carries_only_what_the_worm_reads():
    path = REPO / "deploy" / "modal_worm.py"
    text = path.read_text()
    tree = ast.parse(text)
    assert 'gpu="T4"' in text and "max_containers=1" in text and re.search(r"scaledown_window=\d+", text)
    assert "min_containers" not in text                                       # nothing kept warm: asleep costs nothing
    assert "cpu=(1, 2)" in text and "memory=(8192, 8192)" in text             # limits, so the bill has a ceiling
    carried = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "CARRIED")
    wiring = "data/2026-fly-connectome-doom/raw/openworm/aconnectome_white_1986_whole.csv"
    assert sorted(carried) == sorted(["src", str(C.PAGE.relative_to(REPO)), str(C.DIRECTIONS.relative_to(REPO)),
                                      str(C.SOMA.relative_to(REPO)), wiring])  # each named; never the whole repository
    for rel in carried:
        assert (REPO / rel).exists() or rel == wiring                         # the wiring is downloaded, so it may not be here
    assert 'raise RuntimeError("no page address' in text                         # in the container too: never public as the at-home server
    assert "max_inputs=40" in text                                            # more than the thirty places, so the server is the one that says busy
    assert "add_local_dir(REPO," not in text and "0.0.0.0" in text and "WORM_PAGE_ORIGIN" in text
    assert re.search(r'torch==[\d.]+', text) and re.search(r'transformers==[\d.]+', text)


def test_the_pages_script_is_one_a_browser_will_run():
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not on this machine")
    out = subprocess.run([node, "-e", r"""
const fs=require('fs'),vm=require('vm');const html=fs.readFileSync(process.argv[1],'utf8');
const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]);
if(!scripts.length) throw new Error('no script');
for(const s of scripts) new vm.Script(s);
""", "--", str(C.PAGE)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-600:]
