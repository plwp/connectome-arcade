"""A headless check of the replay page: it loads, a recording opens, the court and the neurons draw, and
moving the playhead changes the score. Needs Firefox and geckodriver on the PATH; nothing else.

    python dives/2026-dishbrain-pong/viewer/build/check_page.py [directory for screenshots]

Serves the viewer directory on localhost, drives Firefox over the WebDriver protocol, and exits non-zero on
the first thing that is wrong.
"""

from __future__ import annotations

import base64
import functools
import http.server
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1]
DRIVER = 4455


def call(method: str, path: str, body: dict | None = None):
    req = urllib.request.Request(f"http://127.0.0.1:{DRIVER}{path}", method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["value"]


def main(argv: list[str] | None = None) -> int:
    shots = Path((argv or sys.argv[1:] or ["."])[0])
    shots.mkdir(parents=True, exist_ok=True)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(VIEWER))
    handler.log_message = lambda *a: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    driver = subprocess.Popen(["geckodriver", "--port", str(DRIVER)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                call("GET", "/status")
                break
            except OSError:
                time.sleep(0.2)
        sid = call("POST", "/session", {"capabilities": {"alwaysMatch": {
            "moz:firefoxOptions": {"args": ["-headless", "--width=1300", "--height=1500"]}}}})["sessionId"]
        run = lambda script: call("POST", f"/session/{sid}/execute/sync", {"script": script, "args": []})  # noqa: E731
        call("POST", f"/session/{sid}/url", {"url": f"http://127.0.0.1:{server.server_port}/index.html"})
        names = run("return (window.PONG_MANIFEST||[]).map(m=>m.name)")
        assert names, "no recordings in the manifest"
        lit = ("const c=document.getElementById(arguments[0]||'{}');const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;"
               "let n=0;for(let i=0;i<d.length;i+=4)if(d[i]+d[i+1]+d[i+2]>60)n++;return n")
        for k, name in enumerate(names):
            run(f"window.PONG_VIEW.open({json.dumps(name)})")
            for _ in range(200):
                state = run("return window.PONG_VIEW.state()")
                if state["name"] == name and state["shown"]:
                    break
                time.sleep(0.2)
            else:
                raise AssertionError(f"{name} did not open")
            run("window.PONG_VIEW.seek(100)")
            early = run("return [document.getElementById('hits').textContent, document.getElementById('misses').textContent]")
            run("window.PONG_VIEW.seek(90000)")
            for _ in range(20):                                    # a busy machine can be slow to draw
                time.sleep(0.3)
                late = run("return [document.getElementById('hits').textContent, document.getElementById('misses').textContent]")
                if late != ["0", "0"]:
                    break
            assert early == ["0", "0"] and int(late[0]) + int(late[1]) > 10, (name, early, late)
            court, cells, line = (run(lit.format(c)) for c in ("court", "cells", "timeline"))
            assert court > 500 and cells > 500 and line > 500, (name, court, cells, line)
            assert "–" not in run("return document.getElementById('hr2').textContent"), name
            run("window.PONG_VIEW.seek(30000); document.getElementById('play').click()")
            time.sleep(1.5)
            run("document.getElementById('play').click()")
            st = run("return window.PONG_VIEW.state()")
            # every tic from the jump to the playhead applied, and applied once: the count of applications
            # is the count of tics passed
            assert st["t"] > 30050 and st["played"] == int(st["t"]) + 1 and st["applied"] == st["played"] - 30001, st
            run("window.PONG_VIEW.seek(119990); document.getElementById('play').click()")
            time.sleep(1.0)
            assert not run("return window.PONG_VIEW.state().playing")              # ran off the end and stopped
            run("document.getElementById('play').click()")
            time.sleep(0.6)
            run("document.getElementById('play').click()")
            st = run("return window.PONG_VIEW.state()")
            # starts over: the jump to tic 0 applies it, playing applies each later tic once
            assert 0 < st["t"] < 2000 and st["played"] == int(st["t"]) + 1 and st["applied"] == st["played"] - 1, st
            poses = []
            for at in range(20000, 110000, 9000):
                run(f"window.PONG_VIEW.seek({at})")
                poses.append(run("return window.PONG_VIEW.state().bend"))
            if name.startswith("worm"):                  # the worm bends, and not the same way at every moment
                moving = {tuple(round(v, 3) for v in p) for p in poses if max(abs(v) for v in p) > 0.01}
                assert len(moving) >= 3, poses
                run("window.PONG_VIEW.seek(20000)")
            else:
                assert not any(poses)
            # the button that lets the worm out on the page: offered for a worm only; out, it crawls and is
            # drawn over the page; pressed again, it is gone
            seen = run("return getComputedStyle(document.getElementById('letout')).display")
            assert (seen == "none") == (not name.startswith("worm")), (name, seen)
            if name.startswith("worm"):
                run("document.getElementById('play').click(); document.getElementById('release').click()")
                for _ in range(50):                        # worm-sim is fetched when the button is first pressed
                    if run("return !!window.PONG_VIEW.loose()"):
                        break
                    time.sleep(0.2)
                else:
                    raise AssertionError((name, "the worm did not come out (worm-sim's files: tools/fetch_data.py --worm)"))
                start = run("return window.PONG_VIEW.loose().head")
                for _ in range(40):                        # a quarter of its length a second, when it is not backing up
                    time.sleep(1.0)
                    out = run("const l=window.PONG_VIEW.loose(); return {head:l.head,len:l.len}")
                    moved = ((out["head"]["x"] - start["x"]) ** 2 + (out["head"]["y"] - start["y"]) ** 2) ** 0.5
                    if moved > 0.5 * out["len"]:
                        break
                else:
                    raise AssertionError((name, moved, out["len"]))
                assert run("return getComputedStyle(document.getElementById('loosenote')).display") != "none"
                assert run(lit.format("loose")) > 300, name
                (shots / f"loose_{k}.png").write_bytes(base64.b64decode(call("GET", f"/session/{sid}/screenshot")))
                run("document.getElementById('release').click(); document.getElementById('play').click()")
                assert run("return window.PONG_VIEW.loose()") is None
                assert run("return getComputedStyle(document.getElementById('loose')).display") == "none"
                assert run("return getComputedStyle(document.getElementById('loosenote')).display") == "none"
                print(name, "ok: let out, crawled", round(moved), "pixels, called back")
            (shots / f"page_{k}.png").write_bytes(base64.b64decode(call("GET", f"/session/{sid}/screenshot")))
            print(name, "ok: lit pixels", court, cells, line, "score at 15 minutes", late)
        run("document.getElementById('play').click()")
        before = run("return window.PONG_VIEW.state().t")
        time.sleep(1.0)
        after = run("return window.PONG_VIEW.state().t")
        assert after > before, "play did not move the playhead"
        call("DELETE", f"/session/{sid}")
    finally:
        driver.terminate()
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
