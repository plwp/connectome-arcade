"""Headless check of live/index.html (Chromium, software GL). Exit 0 only if every check passes."""
import asyncio, json, sys
from pathlib import Path
from playwright.async_api import async_playwright
import io, hashlib
from PIL import Image
LIVE = Path(__file__).parent.parent; PAGE = sys.argv[1] if len(sys.argv) > 1 else (LIVE / "index.html").as_uri(); SHOTS = LIVE / "shots"
fails = []
def ok(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name, detail, flush=True)
    if not cond: fails.append(name)
IGNORE = ("GPU stall", "GL Driver", "WebGL: INVALID_OPERATION: bindTexture")
async def pix(pg, sel):
    raw = await pg.locator(sel).screenshot(); im = Image.open(io.BytesIO(raw)).convert("L"); h = im.histogram()
    return {"max": max(i for i, c in enumerate(h) if c), "bright": sum(h[60:]), "hash": hashlib.md5(im.tobytes()).hexdigest()[:8]}
async def state(pg): return await pg.evaluate("window.flyviz.state()")
async def open_page(b, vw, vh, scale=1, touch=False):
    ctx = await b.new_context(viewport={"width": vw, "height": vh}, device_scale_factor=scale, has_touch=touch, is_mobile=touch)
    pg = await ctx.new_page(); errs = []
    pg.on("console", lambda m: errs.append(f"{m.type}: {m.text}") if m.type in ("error", "warning") else None)
    pg.on("pageerror", lambda e: errs.append("PAGEERROR " + str(e)))
    pg.on("requestfailed", lambda r: errs.append("REQFAILED " + r.url))
    await pg.goto(PAGE, wait_until="networkidle")
    await pg.wait_for_function("window.flyviz && window.flyviz.state().ready", timeout=20000)
    return ctx, pg, errs
async def main():
    SHOTS.mkdir(exist_ok=True)
    async with async_playwright() as p:
        b = await p.chromium.launch(args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist"])
        # ---------- desktop
        ctx, pg, errs = await open_page(b, 1280, 860)
        s0 = await state(pg)
        ok("loads first episode paused at tic 0", s0["ready"] and s0["tic"] == 0 and not s0["playing"], json.dumps(s0))
        ok("no horizontal scroll (desktop)", await pg.evaluate("document.documentElement.scrollWidth - innerWidth") <= 0)
        g, br = await pg.evaluate("document.querySelector('#game').getBoundingClientRect().toJSON()"), await pg.evaluate("document.querySelector('#brain').getBoundingClientRect().toJSON()")
        ok("game left of brain (desktop)", g["right"] <= br["left"] + 1, f"{g['right']:.0f} {br['left']:.0f}")
        await pg.screenshot(path=str(SHOTS / "desktop-start.png"))
        # playback at game speed
        # rate is measured on the page's own frame clock (state.wall), so a slow headless frame rate does not blur it
        await pg.click("#play"); await pg.wait_for_timeout(300); a = await state(pg)
        await pg.wait_for_timeout(2000); bst = await state(pg)
        rate = (bst["t"] - a["t"]) / ((bst["wall"] - a["wall"]) / 1000)
        ok("playback advances at 35 tics a second", bst["t"] - a["t"] > 50 and abs(rate - 35) < 1, f"{rate:.2f} tics/s, {bst['t'] - a['t']:.0f} tics in 2 s")
        await pg.screenshot(path=str(SHOTS / "desktop-playing.png"))
        await pg.click("#play"); c = await state(pg); await pg.wait_for_timeout(500); d = await state(pg)
        ok("pause holds the tic", (not d["playing"]) and c["t"] == d["t"], f"{c['t']} {d['t']}")
        # scrub with the range input
        px0 = await pix(pg, "#frame")
        await pg.evaluate("(v)=>{const r=document.querySelector('#scrub');r.value=v;r.dispatchEvent(new Event('input',{bubbles:true}))}", 330)
        await pg.wait_for_timeout(300); e = await state(pg); px1 = await pix(pg, "#frame")
        ok("scrub moves to the tic asked for", e["tic"] == 330, json.dumps(e))
        ok("scrub changes the game frame, frame is not blank", px0["hash"] != px1["hash"] and px1["max"] > 40, f"{px0} {px1}")
        # scrub by dragging on the timeline
        tl = await pg.evaluate("document.querySelector('#timeline').getBoundingClientRect().toJSON()")
        await pg.mouse.click(tl["left"] + tl["width"] * 0.25, tl["top"] + tl["height"] / 2); await pg.wait_for_timeout(200)
        f = await state(pg)
        ok("click on the timeline scrubs", abs(f["tic"] - 0.25 * f["n"]) <= 0.02 * f["n"] + 2, json.dumps(f))
        # a tic where DNa02 fired lights neurons in the brain
        hot = await pg.evaluate("window.flyviz.firstTicWith('dna02')")
        await pg.evaluate("(v)=>window.flyviz.seek(v)", hot); await pg.wait_for_timeout(300); h = await state(pg)
        ok("neurons light on a tic with spikes, DNa02 among them", h["lit"] > 0 and h["dna02Lit"] > 0, json.dumps(h))
        bp = await pix(pg, "#stage canvas"); ok("brain canvas draws points", h["brain"] and bp["bright"] > 200, str(bp))
        await pg.evaluate("scrollTo(0, document.querySelector('#game').getBoundingClientRect().top + scrollY - 8)"); await pg.wait_for_timeout(200)
        await pg.screenshot(path=str(SHOTS / "desktop-dna02-tic.png"))
        cov = await pg.evaluate("(()=>{const t=document.querySelector('.transport').getBoundingClientRect(),c=document.querySelector('#chain').getBoundingClientRect();return [c.bottom,t.top,innerHeight]})()")
        ok("game, brain, chain and transport fit one 1280x860 screen", cov[0] <= cov[1] + 1 and cov[1] < cov[2], str(cov))
        # speeds
        for label, mult in (("0.25", 0.25), ("2", 2.0)):
            await pg.evaluate("window.flyviz.seek(100)"); await pg.click(f"[data-speed='{label}']"); await pg.click("#play")
            await pg.wait_for_timeout(300); a = await state(pg); await pg.wait_for_timeout(1500); bst = await state(pg)
            await pg.click("#play"); rate = (bst["t"] - a["t"]) / ((bst["wall"] - a["wall"]) / 1000)
            ok(f"speed {label}x plays at {35 * mult:.1f} tics a second", bst["t"] > a["t"] + 5 and abs(rate - 35 * mult) <= 0.03 * 35 * mult, f"{rate:.2f}")
        await pg.click("[data-speed='1']")
        # keyboard: space toggles, arrow steps one tic
        await pg.evaluate("window.flyviz.seek(50)"); await pg.keyboard.press("ArrowRight"); k = await state(pg)
        ok("right arrow steps one tic", k["tic"] == 51, json.dumps(k))
        # pickers: every arm and episode loads and shows its own length; plays to the end and stops
        keys = await pg.evaluate("window.flyviz.keys()")
        ok("six recordings offered", len(keys) == 6, str(keys))
        for key in keys:
            await pg.click(f"[data-ep='{key.rsplit('_', 1)[1]}']"); await pg.click(f"[data-arm='{key.rsplit('_', 1)[0]}']")
            await pg.wait_for_function(f"window.flyviz.state().key === '{key}' && window.flyviz.state().ready", timeout=20000)
            st = await state(pg); want = await pg.evaluate(f"window.FLYDATA['{key}'].n")
            await pg.evaluate("(v)=>window.flyviz.seek(v)", want - 1); await pg.wait_for_timeout(250)
            px = await pix(pg, "#frame"); st2 = await state(pg)
            ok(f"{key} loads, {want} tics, last frame drawn", st["n"] == want and st2["tic"] == want - 1 and px["max"] > 40, f"{st['n']} {px}")
            if key.startswith("reflex"):
                ok(f"{key} lights no neurons", st2["lit"] == 0 and st2["spikes"] == 0)
                await pg.screenshot(path=str(SHOTS / f"desktop-{key}.png"))
        await pg.evaluate("window.flyviz.seek(window.flyviz.state().n - 20)"); await pg.click("#play"); await pg.wait_for_timeout(1500); z = await state(pg)
        ok("playback stops at the end of the game", (not z["playing"]) and z["tic"] == z["n"] - 1 and z["over"], json.dumps(z))
        await pg.screenshot(path=str(SHOTS / "desktop-game-over.png"))
        await pg.screenshot(path=str(SHOTS / "desktop-full.png"), full_page=True)
        ok("no console errors or failed requests (desktop)", not [x for x in errs if not any(i in x for i in IGNORE)], str([x for x in errs if not any(i in x for i in IGNORE)][:6]))
        await ctx.close()
        # ---------- phone
        ctx, pg, errs = await open_page(b, 390, 844, 2, True)
        ok("no horizontal scroll (phone)", await pg.evaluate("document.documentElement.scrollWidth - innerWidth") <= 0, str(await pg.evaluate("[document.documentElement.scrollWidth, innerWidth]")))
        g, br = await pg.evaluate("document.querySelector('#game').getBoundingClientRect().toJSON()"), await pg.evaluate("document.querySelector('#brain').getBoundingClientRect().toJSON()")
        ok("game stacked above brain (phone)", g["bottom"] <= br["top"] + 1, f"{g['bottom']:.0f} {br['top']:.0f}")
        wide = await pg.evaluate("[...document.querySelectorAll('body *')].filter(e=>e.getBoundingClientRect().right>innerWidth+1&&getComputedStyle(e).position!=='fixed').map(e=>e.tagName+'.'+e.className).slice(0,5)")
        ok("nothing overflows the phone viewport", not wide, str(wide))
        hot = await pg.evaluate("window.flyviz.firstTicWith('dna02')"); await pg.evaluate("(v)=>window.flyviz.seek(v)", hot); await pg.wait_for_timeout(300)
        await pg.screenshot(path=str(SHOTS / "phone-top.png"))
        for name, sel in (("phone-game", "#game"), ("phone-brain", "#brain"), ("phone-chain", "#chain"), ("phone-notes", ".notes")):
            await pg.evaluate("(s)=>document.querySelector(s).scrollIntoView({block:'start'})", sel); await pg.wait_for_timeout(150)
            await pg.screenshot(path=str(SHOTS / f"{name}.png"))
        await pg.evaluate("scrollTo(0,0)")
        await pg.tap("#play"); a = await state(pg); await pg.wait_for_timeout(1200); bst = await state(pg)
        ok("playback advances (phone)", bst["t"] > a["t"] + 20, f"{a['t']} {bst['t']}")
        ok("no console errors or failed requests (phone)", not [x for x in errs if not any(i in x for i in IGNORE)], str([x for x in errs if not any(i in x for i in IGNORE)][:6]))
        await ctx.close(); await b.close()
    print("FAILED: " + ", ".join(fails) if fails else "ALL PASS"); sys.exit(1 if fails else 0)
asyncio.run(main())
