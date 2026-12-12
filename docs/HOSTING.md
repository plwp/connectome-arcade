# Hosting the talking worm

The talking worm needs a GPU for a few seconds at a time and nothing in between, so it is set up to run
on a service that starts a machine when someone arrives and stops it a minute after they leave. The file
for that is `deploy/modal_worm.py`, written for [Modal](https://modal.com).

**Not yet done:** this has been run on one desk, with the page on one address and the server on another.
It has not been deployed to Modal. The steps below are from Modal's documentation and the file loads
against Modal's SDK (version 1.7.0), but the first real deploy may need small fixes, and the wake-up time
below is a guess until it is measured there. The 8 GiB memory limit is a hard one and has not been
measured against what the models need on load: if the machine is killed on waking, raise it.

## How it fits together

- **The page** (`dives/2026-fly-connectome-doom/eye/worm_chat.html`, with `worm_rig.json` beside it) is a
  static file. It can live anywhere that serves files. It draws the worm from `worm_rig.json`, so the
  worm is on screen before any server is awake.
- **The server** (`dives.fly_doom.worm_chat`) runs on Modal: the worm model, and the language model on
  one T4 GPU. Asleep, it costs nothing. Hosted, it does not serve the page itself.
- **Waking.** The page makes no call to the server when it loads. The first time a person moves the
  mouse, presses a key or touches the page, it asks the server to wake and shows how long it has been
  waiting. The text in front says what the worm is, and that the sentences are the language model's and
  not a report of feeling. If the server has gone back to sleep by the time of a poke, the page wakes it
  again first and says so.
- **One conversation each.** A visitor's page makes up a random name, kept for that browser tab, and the
  server keeps that visitor's last four lines under it. The server holds up to 500 conversations and
  drops the stalest; they are lost whenever the machine sleeps.
- **A crowd.** Pokes are answered one at a time and the rest wait. Thirty are taken at once; the next
  visitor past that is told the worm is busy and to try again in a moment. While waiting, the page shows
  only "…". How long thirty takes to clear on a T4 has not been measured, nor what a visitor
  sees if their wait outlasts Modal's own time limit on a single request.
- **Nothing is typed.** Visitors choose from the pokes on the page. No text of theirs reaches the
  language model: it reads its fixed instruction, the fixed question and its own earlier lines.

## Who can reach it, and what that can cost

The server answers only requests that say they come from the page's address (`WORM_PAGE_ORIGIN`), so
another website cannot put your worm on its page. **That is not a lock.** Anyone who has the server's
address, which is in the page's source, can write that header by hand. Such a person can:

- keep the machine awake, and billed, for as long as they keep asking;
- fill the thirty places so that real visitors are told the worm is busy, or push visitors'
  conversations out. Every poke taken is answered even if the sender has gone, so up to thirty are
  still worked through after a flood stops.

They cannot make the language model read anything of theirs. There is no limit per visitor or per
address. **What bounds the cost is Modal's spending limit (step 2), so set it.**

## What it costs

Prices read from <https://modal.com/pricing> on 11 December 2026. Check them on the day.

| Item | Price |
|---|---|
| T4 GPU | $0.000150 a second |
| CPU | $0.0000131 a physical core a second |
| Memory | $0.00000222 a GiB a second |
| Starter plan | $0 a month, with $30 of compute credit each month |
| After the last request | the machine stays up, billed, for 60 seconds (set by `scaledown_window`) |

Modal bills CPU and memory at what is asked for or what is used, whichever is more. The file asks for a
T4, one core and 8 GiB, and allows two cores and no more memory:

- **Awake, about $0.65 an hour**, and at most about $0.70 if it uses both cores throughout.
- **The $30 credit is about 46 hours awake a month.**
- **A visit of three minutes is about 5 cents**, with waking and the minute after, taking waking as 40
  seconds (not measured).
- **Visitors who overlap share the one machine.** `max_containers=1` means there is never a second.
- **Kept awake round the clock, by a crowd or by someone doing it on purpose: about $16 to $17 a day,
  about $500 a month.** The spending limit is what stops that.

Not in these figures: Modal charges more if a region is pinned or the machine is made non-preemptible.
The file does neither. Each start also works out the language model's directions afresh, which is part
of why waking takes as long as it does; that could be done once when the image is built, and is not yet.

## Steps

1. **A Modal account**, and its command-line tool signed in (`pip install modal`, then `modal setup` at
   the time of writing; Modal's docs have the current way).
2. **A spending limit.** In Modal, under Settings, Usage & Billing, set the workspace's spend limit. Modal
   stops workloads that would charge past it. Do this before deploying.
3. **The worm's wiring**, which goes into the image from `data/`:

   ```bash
   uv run python tools/fetch_data.py --worm
   ```

4. **Deploy**, naming the address the page will be served from (scheme and host, no path, no trailing
   slash; the deploy stops if it is not given):

   ```bash
   WORM_PAGE_ORIGIN=https://example.org modal deploy deploy/modal_worm.py
   ```

   The first deploy builds the image and downloads the language model into it (about 3 GB), once. It
   prints the server's address.
5. **Point the page at it.** In the copy of `worm_chat.html` you host, put the server's address in

   ```html
   <meta name="worm-api" content="">
   ```

   and host that file with `worm_rig.json` beside it. Left empty, as it is in this repository, the page
   talks to the server it came from, which is how it runs at home.
6. **Measure the wake-up** from asleep a few times, and set `WAKE_S` in the page to what you see.

## If you change the worm

`worm_rig.json` is written from the loaded models. After changing how the worm is joined to the language
model, write it again:

```bash
uv run --extra lm python -m dives.fly_doom.worm_chat --rig-out dives/2026-fly-connectome-doom/eye/worm_rig.json
```

A test holds the file to the worm's neurons, pokes and fixed request, so a stale one fails.

## What goes into the image

Only what `CARRIED` in `deploy/modal_worm.py` names: `src/`, the page, the touch direction
(`worm_topics.npy`), the cell positions (`worm_soma.csv`) and the worm's wiring table from `data/`. Not
the fly's wiring, not the two worm-sim files that `tools/fetch_data.py` downloads (see
[THIRD_PARTY.md](../THIRD_PARTY.md)), not git or anything else. A copy of exactly those files has been
started and poked on a desk. torch and transformers are pinned to the versions in `uv.lock`; whether that
torch build runs on Modal's T4 has not been checked.
