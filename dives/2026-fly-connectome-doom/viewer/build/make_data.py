"""Build the viewer's data files from the logged re-runs. Run from the repository root:
   uv run --extra fly python dives/2026-fly-connectome-doom/viewer/build/make_data.py <live dir> [scored rows]
Reads: <live dir>/log (per-tic logs, frames, every spike), the dive archive (read-only), and the scored rows
the recordings are compared with (default: the third run's, findings/data/episodes_published.jsonl).
Writes: <live dir>/data/manifest.js, <live dir>/data/<arm>_<seed>.js, <live dir>/data/<arm>_<seed>_<n>.webp
"""
import base64, collections, csv, json, random, sys
from pathlib import Path
import numpy as np
from PIL import Image

LIVE = Path(sys.argv[1]); LOG = LIVE / "log"; OUT = LIVE / "data"; OUT.mkdir(exist_ok=True)
from dives.fly_doom.connectome import archive
ARCH = archive()   # the archive the recorder used (DIVES_DATA moves it)
FIRST = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[2] / "findings/data/episodes_published.jsonl"
SEEDS = (29, 25); ARMS = ("fly", "fly_lateral", "reflex"); FLY_ARMS = ("fly", "fly_lateral")
TIC = 699            # samples of the 25 kHz clock per loop tick, as logged (25,000 / 35.71 rounded down by cl-sdk)
STEP = 5             # samples per model step (0.2 ms)
SHEET_COLS, SHEET_N, QUALITY = 10, 100, 46
N_SILENT = 20000     # of the neurons that never fired and are in no named group, how many are drawn: enough for the brain's shape, few enough to stay quick

first = {(r["arm"], r["seed"]): r for r in map(json.loads, open(FIRST))}
z = np.load(ARCH / "derived/connectome_783.npz"); root_ids = z["root_ids"]; N = len(root_ids)
netz = np.load(ARCH / "derived/network_fly_0.npz")
POOL = {ch: netz[f"pool_{ch}"] for ch in (9, 10, 14, 13, 49, 54, 50, 53, 51, 52, 57, 62, 41, 46)}
ann = {}
with open(ARCH / "raw/schlegel-nature/41586_2024_7686_MOESM5_ESM.tsv", newline="") as fh:
    for r in csv.DictReader(fh, delimiter="\t"):
        ann[int(r["root_id"])] = r
rows = [ann[i] for i in root_ids.tolist()]
xyz = np.array([[float(r["pos_x"]) * .004, float(r["pos_y"]) * .004, float(r["pos_z"]) * .04] for r in rows])
centre = xyz.mean(axis=0)
pos = (xyz - centre) * np.array([1, -1, 1])       # micrometres; x = fly's right, y = dorsal (as build/prep.py)
side = np.array([r["side"] for r in rows]); sclass = np.array([r["super_class"] for r in rows])

# ---- per-episode logs and spikes
spikes_all = {a: np.fromfile(LOG / f"spikes_{a}.bin", dtype=np.int64).reshape(-1, 2) for a in FLY_ARMS}
for _sp in spikes_all.values():
    # The source logs the start sample of the 0.2 ms model step. A step is handed to the loop in the read that
    # contains the step's last sample (a tick is 699 samples, not a multiple of 5), so bin by the last sample.
    _sp[:, 0] += STEP - 1
eps, active = {}, set()
for arm in ARMS:
    for seed in SEEDS:
        d = json.loads((LOG / f"{arm}_{seed}.json").read_text()); t = d["tics"]
        ep = dict(arm=arm, seed=seed, row=d["row"], first=first[(arm, seed)], tics=t)
        if arm in FLY_ARMS:
            ts = np.array([x["ts"] for x in t]); assert set(np.diff(ts)) == {TIC}
            sp = spikes_all[arm]
            # check: spikes of the read pools, binned by the loop's own tick windows, equal what the loop was given
            for ch in (49, 54, 9, 14):
                m = np.isin(sp[:, 1], POOL[ch]) & (sp[:, 0] >= ts[0]) & (sp[:, 0] < ts[-1] + TIC)
                mine = np.bincount((sp[m, 0] - ts[0]) // TIC, minlength=len(t))
                theirs = np.array([x["chan"].count(ch) for x in t])
                assert np.array_equal(mine, theirs), (arm, seed, ch)
            # display tic d carries the spikes of loop period d+1: the model's answer to frame d's signal
            lo, hi = ts[0] + TIC, ts[-1] + 2 * TIC
            s = sp[(sp[:, 0] >= lo) & (sp[:, 0] < hi)]
            ep["sp_tic"] = (s[:, 0] - lo) // TIC; ep["sp_sub"] = ((s[:, 0] - lo) % TIC) // STEP; ep["sp_n"] = s[:, 1]
            active |= set(np.unique(s[:, 1]).tolist())
            # also count the first period (before any stimulation) so nothing is silently dropped
            ep["pre_spikes"] = int(((sp[:, 0] >= ts[0]) & (sp[:, 0] < lo)).sum())
        eps[(arm, seed)] = ep

# ---- which neurons are drawn
loom = np.concatenate([POOL[c] for c in (9, 10, 14, 13)]); dna02 = np.concatenate([POOL[49], POOL[54]])
desc = np.flatnonzero(sclass == "descending")
special = set(loom.tolist()) | set(dna02.tolist()) | set(desc.tolist())
rest = sorted(set(range(N)) - special - active)
rnd = random.Random(1809); silent = rnd.sample(rest, N_SILENT)
drawn = np.array(sorted(special | active | set(silent)))
local = -np.ones(N, dtype=np.int64); local[drawn] = np.arange(len(drawn))
group = np.zeros(len(drawn), dtype=np.uint8)          # 0 other
group[local[desc]] = 3; group[local[loom]] = 1; group[local[dna02]] = 2
flags = np.array([1 if i in active else 0 for i in drawn.tolist()], dtype=np.uint8)
q = np.clip(np.round(pos[drawn] * 10), -32000, 32000).astype("<i2")   # 0.1 micrometre units
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()

def cen(idx):
    return [round(float(v), 1) for v in pos[idx].mean(axis=0)]

manifest = dict(
    n_model=int(N), n_drawn=int(len(drawn)), n_active=int(len(active)), n_silent=N_SILENT, n_rest=int(len(rest)),
    n_special=int(len(special)), n_loom=int(len(loom)), n_dna02=int(len(dna02)), n_desc=int(len(desc)),
    pos=b64(q), group=b64(group), active=b64(flags),
    side=b64(np.array([{"left": 0, "right": 1}.get(s, 2) for s in side[drawn]], dtype=np.uint8)),
    labels=dict(loom_left=cen(np.concatenate([POOL[9], POOL[10]])), loom_right=cen(np.concatenate([POOL[14], POOL[13]])),
                dna02_left=cen(POOL[49]), dna02_right=cen(POOL[54])),
    pools={str(k): len(v) for k, v in POOL.items()},
    dna02_local=dict(left=local[POOL[49]].tolist(), right=local[POOL[54]].tolist()),
    tics_per_second=35, frame=[320, 240], sheet=[SHEET_COLS, SHEET_N], episodes=[],
)

total_bytes = 0
for (arm, seed), ep in eps.items():
    t = ep["tics"]; n = len(t); key = f"{arm}_{seed}"
    frames = np.load(LOG / f"{key}_frames.npz")["frames"]; assert len(frames) == n == ep["row"]["survived"]
    sheets = []
    for k in range(0, n, SHEET_N):
        chunk = frames[k:k + SHEET_N]; rws = (len(chunk) + SHEET_COLS - 1) // SHEET_COLS
        im = Image.new("L", (320 * SHEET_COLS, 240 * rws))
        for i, f in enumerate(chunk):
            im.paste(Image.fromarray(f), ((i % SHEET_COLS) * 320, (i // SHEET_COLS) * 240))
        name = f"{key}_{k // SHEET_N}.webp"; im.save(OUT / name, "WEBP", quality=QUALITY, method=6)
        sheets.append(name); total_bytes += (OUT / name).stat().st_size
    balls = [[[round(o[3]), round(o[2])] for o in x["objects"] if o[1] == "DoomImpBall"] for x in t]
    imps = [[[round(o[3]), round(o[2])] for o in x["objects"] if o[1] == "DoomImp"] for x in t]
    rec = dict(
        key=key, arm=arm, seed=seed, n=n, sheets=sheets, row=ep["row"], first=ep["first"],
        eL=[round(x["energy"][0], 4) for x in t], eR=[round(x["energy"][1], 4) for x in t],
        act=[x["action"] for x in t], health=[round(x["health"]) for x in t],
        py=[round(x["py"], 1) for x in t], px=[round(x["px"], 1) for x in t], balls=balls, imps=imps,
    )
    if arm in FLY_ARMS:
        rec.update(
            sL=[x["sent"][0] for x in t], sR=[x["sent"][1] for x in t],
            dL=[x["chan"].count(49) for x in t], dR=[x["chan"].count(54) for x in t],
            total=[x["total"] for x in t],
            n_spikes=int(len(ep["sp_n"])), pre_spikes=ep["pre_spikes"],
            sp_tic=b64(ep["sp_tic"].astype("<u2")), sp_sub=b64(ep["sp_sub"].astype(np.uint8)),
            sp_n=b64(local[ep["sp_n"]].astype("<u4")),
        )
        assert (local[ep["sp_n"]] >= 0).all()
    body = "window.FLYDATA=window.FLYDATA||{};window.FLYDATA[%s]=%s;" % (json.dumps(key), json.dumps(rec, separators=(",", ":")))
    (OUT / f"{key}.js").write_text(body); total_bytes += len(body)
    manifest["episodes"].append(dict(key=key, arm=arm, seed=seed, n=n, first=ep["first"]["survived"],
                                     same_row=ep["row"] == ep["first"]))
    print(key, "tics", n, "first run", ep["first"]["survived"], "row identical" if ep["row"] == ep["first"] else f"ROW DIFFERS {ep['row']} vs {ep['first']}",
          "spikes", len(ep.get("sp_n", [])), "pre", ep.get("pre_spikes"))
# never-moves value from the first run, for the survival bars only (not re-recorded)
manifest["still_first"] = {str(s): first[("still", s)]["survived"] for s in SEEDS}
body = "window.FLYMANIFEST=" + json.dumps(manifest, separators=(",", ":")) + ";"
(OUT / "manifest.js").write_text(body); total_bytes += len(body)
print("drawn", len(drawn), "active", len(active), "special", len(special), "loom", len(loom), "dna02", len(dna02), "desc", len(desc))
print("labels", manifest["labels"]); print("data bytes", total_bytes)
