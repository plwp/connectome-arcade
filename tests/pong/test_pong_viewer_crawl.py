"""The worm let out on the replay page is run by worm-sim (vendor/worm-sim, MIT), not drawn. These tests hold
the copy to what was taken, the page's use of it to what worm-sim's own page does, and the button to its word.

Two of worm-sim's three files are not in this repository: `tools/fetch_data.py` downloads them (THIRD_PARTY.md
says why). The tests that run worm-sim are skipped until it has."""

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

VIEWER = Path(__file__).resolve().parents[2] / "dives" / "2026-dishbrain-pong" / "viewer"
PAGE = VIEWER / "index.html"
VENDOR = VIEWER / "vendor" / "worm-sim"
FETCHED = {"constants.js": "4a5e6bfbf4a3952d75f886d173ec7ccda1c2a8f652d4507bbedc42ab85bb1612",
           "connectome.js": "b3d3898e5d03351b68eacba8da9f49673a2ec3f19b8489c25b573b66e5670da4"}

# worm-sim with this page's Wild on top, in a bare context; its noise comes from a seeded Math.random
_WILD = r"""
const fs=require('fs'),vm=require('vm'),path=require('path'); const V=path.dirname(process.argv[1]);
let z=+process.argv[2]; const ctx={Math:Object.create(Math),console,Float32Array,Array,window:{}};
ctx.Math.random=()=>((z=(1664525*z+1013904223)>>>0)/4294967296);
vm.createContext(ctx);
for(const f of ['vendor/worm-sim/constants.js','vendor/worm-sim/connectome.js','vendor/worm-sim/body.js']) vm.runInContext(fs.readFileSync(path.join(V,f),'utf8'),ctx,{filename:f});
const html=fs.readFileSync(process.argv[1],'utf8'), parts=html.split('/* wild:begin */');
if(parts.length!==2) throw new Error('Wild not found');
vm.runInContext(parts[1].split('/* wild:end */')[0],ctx);
const run=code=>vm.runInContext(code,ctx), say=x=>console.log(JSON.stringify(x));
const span=B=>{let L=0; for(let q=1;q<B.x.length;q++) L+=Math.hypot(B.x[q]-B.x[q-1],B.y[q]-B.y[q-1]); return L};
"""


def _node(script, *args):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not on this machine")
    if script.startswith(_WILD) and not all((VENDOR / name).exists() for name in FETCHED):
        pytest.skip("worm-sim is not downloaded: run tools/fetch_data.py --worm")
    out = subprocess.run([node, "-e", script, "--", str(PAGE), *args], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def _sha(name):
    return hashlib.sha256((VENDOR / name).read_bytes()).hexdigest()


def test_the_copy_of_worm_sim_is_what_was_taken_and_says_whose_it_is():
    for name, want in FETCHED.items():
        assert not (VENDOR / name).exists() or _sha(name) == want
    assert _sha("body.js") == "51b0cfd27a9f6ffde3f683f6a467d3a906bd4370232769caf154693293760f8e"
    body = (VENDOR / "body.js").read_text()
    head, rest = body.split("var VIEW = VIEW || { w: 0, h: 0 };\n\n")
    assert "heyseth/worm-sim" in head and "32a3240b9d" in head and "MIT" in head
    assert rest.startswith("var PhysicsWorm = function (numNodes, segmentLength) {") and rest.rstrip().endswith("};")
    licence = (VENDOR / "LICENSE.md").read_text()
    assert licence.startswith("MIT License") and "Seth Miller" in licence
    readme = (VENDOR / "README.md").read_text()
    assert "32a3240b9d" in readme and "not the model that played Pong" in readme
    assert "Built in by hand" in readme and "tools/fetch_data.py" in readme


def test_the_two_files_of_other_ancestry_are_fetched_at_their_commit_and_never_committed():
    """connectome.js says it is based on a GPL-2.0 project and constants.js holds wiring with no licence stated at
    its source, so neither is passed on from here. The fetch pins both to the commit and hashes the copy was held to."""
    import importlib.util
    repo = VIEWER.parents[2]
    spec = importlib.util.spec_from_file_location("fetch_data", repo / "tools" / "fetch_data.py")
    fetch_data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch_data)
    rows = {Path(rel).name: (rel, url, sha) for rel, url, sha in fetch_data.WORM_SIM}
    assert set(rows) == set(FETCHED)
    for name, (rel, url, sha) in rows.items():
        assert repo / rel == VENDOR / name and sha == FETCHED[name]
        assert url == f"https://raw.githubusercontent.com/heyseth/worm-sim/32a3240b9ddfad0d8fcd5ab0fe5b0acb3de97ca5/js/{name}"
    ignored = (repo / ".gitignore").read_text().split()
    for name in FETCHED:
        assert f"/dives/2026-dishbrain-pong/viewer/vendor/worm-sim/{name}" in ignored
    git = shutil.which("git")
    if git and (repo / ".git").exists():
        tracked = subprocess.run([git, "-C", str(repo), "ls-files", str(VENDOR)], capture_output=True, text=True).stdout.split()
        assert sorted(Path(t).name for t in tracked) == ["LICENSE.md", "README.md", "body.js"]


def test_asked_to_run_worm_sim_without_its_files_the_crawl_says_how_to_get_them(tmp_path, monkeypatch):
    from dives.pong import crawl
    monkeypatch.setattr(crawl, "VIEWER", tmp_path)
    with pytest.raises(FileNotFoundError, match="tools/fetch_data.py --worm"):
        crawl.worm_sim(1.0, 0)


def test_the_page_says_whose_worm_it_is_and_what_it_is_not():
    page = PAGE.read_text()
    note = page[page.index('<span id="loosenote" hidden>'):]
    note = note[:note.index("</span>")]
    assert 'href="https://github.com/heyseth/worm-sim"' in note and "Seth Miller and contributors, MIT licence" in note
    assert "Nothing on this page steers it" in note
    assert "It has the whole page to crawl on, not just the part in view" in note
    assert "built in by hand, not read from the wiring" in note
    assert "It is not the model that played Pong" in note
    assert "drawn, not simulated" not in page             # the drawn crawl is gone, and so is its label


def test_every_neuron_worm_sim_runs_has_a_cell_on_the_panel_to_light():
    """The dots are the Pong model's cells; each is lit by worm-sim's neuron of the same name. The list of
    names the page loads is the model's own, in the recordings' order, and holds every neuron worm-sim has."""
    text = (VIEWER / "data" / "worm_names.js").read_text()
    names = json.loads(text[text.index("=") + 1:text.rindex(";")])
    assert len(names) == 299 and len(set(names)) == 299
    try:
        from dives.pong import explore
        assert names == list(explore.worm_names())
    except (ImportError, FileNotFoundError):   # numba missing, or the wiring table not downloaded
        pass
    got = _node(_WILD + "run('BRAIN.setup()'); say(run('BRAIN.neurons'));", "1")
    assert len(got) == 272 and set(got) <= set(names)
    missing = sorted(set(names) - set(got))
    assert len(missing) == 27 and {"HSNL", "HSNR", "VC1", "VC5", "I1L", "M5", "NSMR"} <= set(missing)
    assert sum(m.startswith("VC") for m in missing) == 5 and sum(m.startswith("HSN") for m in missing) == 2
    page = PAGE.read_text()
    assert "272 of them are lit by worm-sim's neuron of the same name" in page
    assert "The other 27 (the pharynx's cells, HSN and the VC cells) have none in worm-sim and stay dim" in page
    for name in ("AVAL", "AVBR", "ASHL", "PLMR", "VB5", "DA3", "SMDVL"):
        assert name in got


def test_the_worm_is_laid_straight_where_it_lay_and_inside_the_window():
    got = _node(_WILD + r"""
const c=run("var c=Wild(250,97); c.place(300,200,360,280,900,600); c"), B=c.shape();
const d=run("var d=Wild(250,97); d.place(300,-500,360,-420,900,600); d"), D=d.shape();
const e=run("var e=Wild(250,97); e.place(880,640,820,560,900,600); e"), E=e.shape();
const ends=S=>[[S.x[0],S.y[0]],[S.x[96],S.y[96]],[S.x[48],S.y[48]],[S.nx[48],S.ny[48]]];
say({inside:ends(B),above:ends(D),corner:ends(E),head:c.head(),doing:c.doing(),len:c.len,span:span(B)});
""", "1")
    head, tail, mid, normal = got["inside"]
    assert head == pytest.approx([300, 200], abs=1e-3) and got["head"] == pytest.approx({"x": 300, "y": 200}, abs=1e-3)
    assert tail == pytest.approx([450, 400], abs=1e-3)        # a three-four-five triangle, 250 long, toward the tail it was given
    assert mid == pytest.approx([375, 300], abs=1e-3)
    assert normal == pytest.approx([-0.8, 0.6], abs=1e-4)     # head-to-tail, turned a quarter: the belly's side
    assert got["len"] == 250 and got["span"] == pytest.approx(250, abs=0.01)
    assert got["doing"] == "forward"
    # let out above the window (the panel scrolled away): moved straight down, just inside the top
    head, tail, _, _ = got["above"]
    assert head == pytest.approx([300, 10], abs=1e-3) and tail == pytest.approx([450, 210], abs=1e-3)
    # and below the bottom edge, heading down and right: moved up
    head, tail, _, _ = got["corner"]
    assert head == pytest.approx([880, 590], abs=1e-3) and tail == pytest.approx([730, 390], abs=1e-3)


def test_left_alone_it_crawls_at_a_worms_pace_with_bends_running_head_to_tail():
    """Two minutes in a window too big to meet an edge. Going forward it covers between a tenth and three
    tenths of its length a second (worm-sim's own measure gives about 0.18; real worms about 0.2), its
    head swings about once every two seconds, a bend at the neck is at mid-body a moment later, and it
    backs up now and then. Its length stays its length within a few parts in a hundred."""
    got = _node(_WILD + r"""
const c=run("var c=Wild(240,97); c.place(50000,50000,50240,50000,100000,100000); c");
let fwd=0, n=0, back=0, was='forward', lo=1e9, hi=0, flips=0, sign=0, prev=null, lead=0, lag=0, pairs=0; const neck=[], mid=[], going=[];
for(let i=0;i<7200;i++){c.step(1/60,100000,100000); const B=c.shape(), d=c.doing(); let cx=0, cy=0;
  for(let q=0;q<97;q++){cx+=B.x[q]/97; cy+=B.y[q]/97}
  if(prev&&d==='forward'&&was==='forward'){const hx=B.x[0]-B.x[96], hy=B.y[0]-B.y[96], hl=Math.hypot(hx,hy); fwd+=((cx-prev[0])*hx+(cy-prev[1])*hy)/hl; n++}
  if(d==='back'&&was!=='back') back++;
  prev=[cx,cy]; was=d; const L=span(B); lo=Math.min(lo,L); hi=Math.max(hi,L);
  const b=c.bends(); neck.push(b[6]||0); mid.push(b[12]||0); going.push(d==='forward'); if(b.length>20){ const s=Math.sign(b[2]); if(s&&sign&&s!==sign&&Math.abs(b[2])>.05) flips++; if(s&&Math.abs(b[2])>.05) sign=s}}
/* going forward, is a bend a sixth of the way down the body found a third of the way down afterward, or beforehand? */
const corr=shift=>{let s=0; for(let i=600;i<neck.length-120;i++) if(going[i]&&going[i+shift]) s+=neck[i]*mid[i+shift]; return s};
say({pace:fwd/(n/60)/240,forward_share:n/7200,backs:back,span:[lo,hi],swings_a_second:flips/2/120,later:corr(20),earlier:corr(-20),lit:[c.lit('AVBL'),c.lit('NOSUCH')]});
""", "5")
    assert 0.10 < got["pace"] < 0.30
    assert got["forward_share"] > 0.6
    assert 1 <= got["backs"] <= 12
    assert 0.25 < got["swings_a_second"] < 0.9
    assert got["later"] > 0 > got["earlier"]                               # a third of a second afterward, not before
    assert 0.9 * 240 < got["span"][0] and got["span"][1] < 1.25 * 240
    assert 0 <= got["lit"][0] <= 1 and got["lit"][1] == 0


def test_a_bend_worm_sim_calls_bellyward_curls_toward_the_side_the_page_draws_the_belly():
    got = _node(_WILD + r"""
const c=run("var c=Wild(240,97); c.place(50000,50000,50240,50000,100000,100000); c"); let agree=0, seen=0;
for(let i=0;i<3600;i++){c.step(1/60,100000,100000); if(i%20) continue; const b=c.bends(), B=c.shape();
  for(const j of [6,12,18,24,30]){ if(Math.abs(b[j])<.08) continue; const q=Math.round(j/34*96);
    const inward=(B.x[q-3]+B.x[q+3]-2*B.x[q])*B.nx[q]+(B.y[q-3]+B.y[q+3]-2*B.y[q])*B.ny[q]; seen++; if(Math.sign(inward)===Math.sign(b[j])) agree++}}
say({seen:seen,agree:agree});
""", "3")
    assert got["seen"] > 200 and got["agree"] / got["seen"] > 0.97


@pytest.mark.parametrize(("width", "height", "length", "seed"), [(900, 600, 240, 7), (390, 844, 234, 9)])
def test_in_a_window_it_stays_in_and_backs_off_when_its_nose_meets_the_edge(width, height, length, seed):
    """Four minutes on a page the size of a desktop window and of a phone's. No point of its midline comes nearer the edge than its half-width.
    Its nose does meet the edge, and when it does worm-sim's nose touch neurons are excited for two
    seconds; within those two seconds it is backing up, nearly every time."""
    got = _node(_WILD + r"""
const [w,h,len]=process.argv.slice(3).map(Number);
const pad=.03*len, c=run(`var c=Wild(${len},97,${pad}); c.place(${w/2},${h/2},${w/2+len},${h/2},${w},${h}); c`);
const runs={nose:[],tail:[]}, on={nose:0,tail:0};
let deep=1e9, touches=0, answered=0, since=-1, backed=false, was=0, quarters=new Set(), held=0, ash=0, ashQuiet=0, nq=0, nt=0, plm=0, plmQuiet=0, pt=0, pq=0;
for(let i=0;i<14400;i++){c.step(1/60,w,h); const t=c.touched(), B=c.shape(), p=c.head(); quarters.add((p.x>w/2)+2*(p.y>h/2));
  for(let q=0;q<97;q+=4) deep=Math.min(deep,B.x[q],w-B.x[q],B.y[q],h-B.y[q]);
  if(t.times>was){ if(since>=0&&backed) answered++; touches++; since=0; backed=false; was=t.times }
  if(since>=0){ if(since===119) held+=t.nose?1:0; if(since<120&&c.doing()==='back') backed=true; since++ }
  if(t.nose){ash+=c.lit('ASHL'); nt++} else {ashQuiet+=c.lit('ASHL'); nq++}
  if(t.tail){plm+=c.lit('PLML'); pt++} else {plmQuiet+=c.lit('PLML'); pq++}
  for(const end of ['nose','tail']){ if(t[end]) on[end]++; else if(on[end]){runs[end].push(on[end]); on[end]=0} }}
if(since>=120&&backed) answered++; 
say({deep:deep,pad:pad,touches:touches,answered:answered,quarters:quarters.size,ash:[ash/nt,ashQuiet/nq],plm:[plm/pt,plmQuiet/pq],nose:[Math.min(...runs.nose),runs.nose.length],tail:[Math.min(...runs.tail),runs.tail.length]});
""", str(seed), str(width), str(height), str(length))
    assert got["deep"] >= got["pad"] - 0.01              # held in by the body's half-width, so the outline stays on too
    assert got["nose"][1] >= 5 and 120 <= got["nose"][0] < 140           # felt for two seconds from the last moment at the edge
    assert got["tail"][1] >= 1 and 60 <= got["tail"][0] < 80             # and a tail for one
    assert got["touches"] >= 5
    assert got["answered"] >= 0.8 * (got["touches"] - 1)
    assert got["ash"][0] > got["ash"][1] + 0.2           # the nose touch neuron ASHL is busier while the nose is at the edge
    assert got["plm"][0] > got["plm"][1] + 0.2           # and the tail touch neuron PLML while the tail is
    assert got["quarters"] >= 3


def test_it_keeps_real_time_whatever_the_frame_rate():
    """One tick of worm-sim is a sixtieth of a second: a frame of that length is one tick, a slow frame is
    made up for with up to four, and a stalled tab does not make it race afterward. Each tick moves the body four times."""
    got = _node(_WILD + r"""
run("var bodies=0, P0=PhysicsWorm; PhysicsWorm=function(n,s){P0.call(this,n,s); var u=this.update, me=this; this.update=function(a){bodies++; return u.call(me,a)}}");
const c=run("var c=Wild(240,97); c.place(500,500,740,500,1000,1000); var ticks=0, inner=BRAIN.update; BRAIN.update=function(b){ticks++; return inner.call(BRAIN,b)}; c");
const count=()=>run('ticks'), seen=[];
c.step(1/60,1000,1000); seen.push(count());
c.step(1/30,1000,1000); seen.push(count());
c.step(1/120,1000,1000); seen.push(count()); c.step(1/120,1000,1000); seen.push(count());
c.step(5,1000,1000); seen.push(count());
c.step(1/60,1000,1000); seen.push(count());
say({ticks:seen,bodies:run('bodies')});
""", "1")
    assert got["ticks"] == [1, 3, 3, 4, 8, 9]
    assert got["bodies"] == 4 * 9                       # worm-sim moves the body four times for each step of the brain


_BUTTON = r"""
const html=require('fs').readFileSync(process.argv[1],'utf8');
const from=html.indexOf('var loose=null'), to=html.indexOf('function drawLoose(){');
if(from<0||to<from) throw new Error('release and recall not found');
const nodes={}; global.$=id=>nodes[id]||(nodes[id]={style:{},setAttribute(k,v){this[k]=v},getBoundingClientRect:()=>({left:100,top:50,width:360}),click(){this.clicks=(this.clicks||0)+1}});
global.window={innerWidth:+process.argv[2],innerHeight:+process.argv[3],scrollX:7,scrollY:1000};
global.PTS=97; global.BODY=.9; global.asked=1; global.settled=1;
const made=[], placed=[]; global.Wild=(len,pts,pad)=>{made.push([len,pts,pad]); return {place(...a){placed.push(a)}}};
const m=html.match(/var WILD=\[[^\]]*\];/); if(!m) throw new Error('list of files not found'); require('vm').runInThisContext(m[0]);
const fetched=[]; let fail=false, hold=null; global.loadScript=src=>{fetched.push(src); return fail?Promise.reject(new Error('no')):(hold||Promise.resolve())};
/* the panel's worm: straight across the panel, head on the left */
global.wormNow=()=>({x:Float32Array.from({length:97},(_,k)=>.05+.9*k/96),y:new Float32Array(97).fill(.25)});
global.S=null; global.t=0; const sought=[]; global.seek=x=>sought.push(x);
let keys=null; global.document={addEventListener:(what,f)=>{if(what==='keydown') keys=f},documentElement:{scrollWidth:+process.argv[2]+7,scrollHeight:2600}};
const run=require('vm').runInThisContext;
run(html.slice(from,to));
/* the page's own click handler and its own key handler */
const click=html.match(/\$\('release'\)\.onclick=function\(\)\{[^\n]*\};/); if(!click) throw new Error('click handler not found');
run(click[0]);
const k0=html.indexOf("document.addEventListener('keydown'"), k1=html.indexOf('});',k0)+3; if(k0<0) throw new Error('key handler not found');
run(html.slice(k0,k1));
const press=()=>$('release').onclick(), key=k=>keys({key:k,target:{tagName:'BODY'},preventDefault(){}});
const settle=()=>new Promise(r=>setTimeout(r,5));
const look=()=>({out:!!loose,shown:$('loose').style.display||'',text:$('release').textContent||'',pressed:$('release')['aria-pressed']||'',note_hidden:$('loosenote').hidden??null,disabled:!!$('release').disabled});
const seen={}; const say=x=>console.log(JSON.stringify(x));
(async()=>{
"""
_BUTTON_END = "\nsay({seen:seen,made:made,placed:placed,fetched:fetched,sought:sought,plays:$('play').clicks||0});})();"

_HOME = {"out": False, "shown": "", "text": "", "pressed": "", "note_hidden": None, "disabled": False}
_OUT = {"out": True, "shown": "block", "text": "Call the worm back", "pressed": "true", "note_hidden": False, "disabled": False}
_BACK = {"out": False, "shown": "none", "text": "Release the worm", "pressed": "false", "note_hidden": True, "disabled": False}
_FILES = ["vendor/worm-sim/constants.js", "vendor/worm-sim/connectome.js", "vendor/worm-sim/body.js", "data/worm_names.js"]


def _button(script, width=1200, height=800):
    return _node(_BUTTON + script + _BUTTON_END, str(width), str(height))


def test_the_button_fetches_worm_sim_once_lets_a_worm_out_where_it_lies_and_calls_it_back():
    got = _button(r"""
press(); await settle(); seen.nothing_loaded=look();
S={d:{}}; press(); await settle(); seen.culture=look();
S={d:{body:{slender:.02}}}; asked=2; press(); await settle(); seen.another_on_its_way=look(); seen.fetched_before=fetched.length;
settled=2; press(); seen.while_fetching=look(); await settle(); seen.pressed=look();
await release(); seen.released_again=look();
press(); seen.pressed_again=look();
recall(); seen.recalled_again=look();
press(); await settle(); seen.out_a_second_time=look();
""")
    assert got["seen"]["fetched_before"] == 0                 # nothing is fetched for a visitor who never lets it out
    waiting = dict(_HOME, disabled=True)
    assert got["seen"] == {"nothing_loaded": _HOME, "culture": _HOME, "another_on_its_way": _HOME, "fetched_before": 0,
                           "while_fetching": waiting, "pressed": _OUT, "released_again": _OUT, "pressed_again": _BACK,
                           "recalled_again": _BACK, "out_a_second_time": _OUT}
    assert got["fetched"] == _FILES                           # in this order, and once, though it was let out twice
    assert len(got["made"]) == 2 and len(got["placed"]) == 2
    length, points, pad = got["made"][0]
    assert pad == pytest.approx(0.02 * length)              # the body's half-width, as the panel draws it
    hx, hy, tx, ty, w, h = got["placed"][0]
    scale = 360 / 720                                         # the panel is drawn 720 wide and shown 360 wide
    assert points == 97 and (w, h) == (1207, 2600)            # the whole page, not the window
    assert length == pytest.approx(0.9 * 672 * scale)         # as long as it lies in the panel
    # where it lies on the page: the panel's place in the window, and how far the page is scrolled (7 across, 1000 down)
    assert (hx, hy) == pytest.approx((7 + 100 + (24 + 0.05 * 672) * scale, 1000 + 50 + (24 + 0.25 * 672) * scale))
    assert (tx, ty) == pytest.approx((hx + length, hy))       # toward the tail, as it lies


def test_a_worm_is_not_let_out_into_a_session_chosen_while_it_was_being_fetched():
    got = _button(r"""
let open; hold=new Promise(r=>open=r);
S={d:{body:{slender:.02}}}; press(); seen.fetching=look();
asked=2; open(); await settle(); seen.another_chosen=look();
settled=2; S={d:{}}; await settle(); seen.a_culture_now=look();
hold=null; S={d:{body:{slender:.02}}}; press(); await settle(); seen.asked_again=look();
""")
    assert got["seen"]["fetching"] == dict(_HOME, disabled=True)
    assert got["seen"]["another_chosen"] == _HOME and got["seen"]["a_culture_now"] == _HOME
    assert got["seen"]["asked_again"] == _OUT
    assert len(got["made"]) == 1


def test_a_worm_called_back_or_overtaken_while_being_fetched_does_not_come_out():
    got = _button(r"""
let open; hold=new Promise(r=>open=r);
S={d:{body:{slender:.02}}}; press(); key('Escape'); open(); await settle(); seen.escaped=look();
hold=new Promise(r=>open=r); fetching=null; press(); asked=2; settled=2; open(); await settle(); seen.another_worm_session_settled=look();
hold=null; press(); await settle(); seen.asked_again=look();
""")
    assert got["seen"]["escaped"] == _HOME
    assert got["seen"]["another_worm_session_settled"] == _HOME
    assert got["seen"]["asked_again"] == _OUT
    assert len(got["made"]) == 1


def test_if_worm_sim_cannot_be_fetched_the_button_says_so_and_can_be_tried_again():
    got = _button(r"""
fail=true; S={d:{body:{slender:.02}}}; press(); await settle(); seen.failed=look(); seen.tried=fetched.length;
fail=false; press(); await settle(); seen.again=look();
""")
    assert got["seen"]["failed"] == dict(_HOME, text="The worm could not be fetched. Try again")
    assert got["seen"]["tried"] == 1                          # it stopped at the first file
    assert got["seen"]["again"] == _OUT
    assert got["fetched"] == _FILES[:1] + _FILES


def test_escape_calls_the_worm_back_and_the_other_keys_still_do_their_work():
    got = _button(r"""
S={d:{body:{slender:.02}}}; press(); await settle(); seen.out=look().out;
key('ArrowRight'); seen.after_arrow=look().out;
key(' '); seen.after_space=look().out;
key('Escape'); seen.after_escape=look();
key('Escape'); seen.twice=look().out;
""")
    assert got["seen"]["out"] is True and got["seen"]["after_arrow"] is True and got["seen"]["after_space"] is True
    assert got["seen"]["after_escape"] == _BACK
    assert got["seen"]["twice"] is False
    assert got["sought"] == [1000] and got["plays"] == 1


@pytest.mark.parametrize(("width", "height", "limit"), [(400, 300, 300), (300, 900, 300), (1200, 800, None)])
def test_a_worm_too_long_for_the_window_is_made_shorter(width, height, limit):
    got = _button("S={d:{body:{slender:.02}}}; press(); await settle();", width, height)
    assert got["made"][0][0] == pytest.approx(0.6 * limit if limit else 0.9 * 672 * 0.5)
    assert got["placed"][0][4:] == [width + 7, 2600]


@pytest.mark.parametrize(("playing", "speed"), [(False, 1), (True, 1), (True, 60)])
def test_each_frame_steps_the_loose_worm_by_the_frames_own_time(playing, speed):
    """The page's own frame function, run for a frame that took fifty thousandths of a second: the worm is
    stepped by that, on the whole page (3000 pixels tall here, in a window 567 tall), whatever the replay is
    doing and however fast; and a frame that took a second is counted as a tenth."""
    got = _node(r"""
const html=require('fs').readFileSync(process.argv[1],'utf8');
const from=html.indexOf('function frame(now){'), to=html.indexOf('function seek(to){');
if(from<0||to<from) throw new Error('frame not found');
global.requestAnimationFrame=()=>{}; global.window={innerWidth:1234,innerHeight:567,scrollX:0,scrollY:300};
global.document={documentElement:{scrollWidth:1234,scrollHeight:3000}};
const g0=html.indexOf('function ground(){'), g1=html.indexOf('\n}',g0)+2; if(g0<0) throw new Error('ground not found'); require('vm').runInThisContext(html.slice(g0,g1));
global.S={d:{body:null},tics:1e6}; global.glow=new Float32Array(3); global.t=0; global.played=0; global.lastNow=950;
global.playing=process.argv[2]==='1'; global.speed=+process.argv[3]; global.TPS=100; global.SEGS=24;
global.advance=()=>{}; global.render=()=>{}; global.drawCells=()=>{}; let drawn=0; global.drawLoose=()=>{drawn++};
const steps=[]; global.loose={step:(...a)=>steps.push(a)};
require('vm').runInThisContext(html.slice(from,to));
frame(1000); frame(2000); loose=null; frame(2050);
console.log(JSON.stringify({steps:steps,drawn:drawn}));
""", "1" if playing else "0", str(speed))
    assert got["drawn"] == 2
    assert got["steps"][0] == [pytest.approx(0.05), 1234, 3000]
    assert got["steps"][1] == [pytest.approx(0.1), 1234, 3000]
    assert len(got["steps"]) == 2                         # and not at all once it is called back


def test_the_worm_is_drawn_where_it_is_on_the_page_as_the_page_scrolls():
    """The canvas covers the window and stays put; the worm's place is on the page. Scrolled 300 down, a
    worm 400 down the page is drawn 100 from the window's top; and a short page is no smaller than the window."""
    got = _node(r"""
const html=require('fs').readFileSync(process.argv[1],'utf8');
const g0=html.indexOf('function ground(){'), g1=html.indexOf('\n}',g0)+2, d0=html.indexOf('function drawLoose(){'), d1=html.indexOf('\n}',d0)+2;
if(g0<0||d0<0) throw new Error('not found');
global.window={innerWidth:800,innerHeight:600,scrollX:20,scrollY:300,devicePixelRatio:2,PONG_WORM_NAMES:['A','B']};
global.document={documentElement:{scrollWidth:800,scrollHeight:2000}};
const calls=[]; const c=new Proxy({}, {get:(t,k)=>k in t?t[k]:(...a)=>{calls.push([k,...a])}, set:(t,k,v)=>{t[k]=v; return true}});
global.page={width:0,height:0,getContext:()=>c}; global.PTS=3; global.ROLE=['#000','#111'];
global.halfWidth=()=>.05; global.S={d:{shown:2,role:[0,1],body:{s:[0,1],across:[0,0]}}};
global.loose={len:100,shape:()=>({x:[100,150,200],y:[400,400,400],nx:[0,0,0],ny:[1,1,1]}),lit:n=>n==='B'?1:0};
const run=require('vm').runInThisContext; run(html.slice(g0,g1)); run(html.slice(d0,d1));
drawLoose(); drawLoose(); const full=ground();
document.documentElement.scrollHeight=100; document.documentElement.scrollWidth=100;
console.log(JSON.stringify({size:[page.width,page.height],order:calls.map(a=>a[0]).filter(k=>['setTransform','clearRect','translate','fill','arc','stroke'].includes(k)).join(' '),reset:calls.filter(a=>a[0]==='setTransform'),cleared:calls.filter(a=>a[0]==='clearRect'),moved:calls.filter(a=>a[0]==='translate'),dots:calls.filter(a=>a[0]==='arc').map(a=>a.slice(1,4)).slice(0,2),full:full,short:ground()}));
""")
    assert got["size"] == [1600, 1200]
    # each frame starts afresh (or the shifts would pile up), clears the window, shifts by the scroll, fills and
    # outlines the body, then fills each cell
    frame = "setTransform clearRect translate fill stroke arc fill arc fill"
    assert got["order"] == frame + " " + frame
    assert got["reset"] == [["setTransform", 2, 0, 0, 2, 0, 0]] * 2 and got["cleared"] == [["clearRect", 0, 0, 800, 600]] * 2
    assert got["moved"] == [["translate", -20, -300]] * 2
    assert got["full"] == {"w": 800, "h": 2000, "x": 20, "y": 300}
    assert got["short"] == {"w": 800, "h": 600, "x": 20, "y": 300}
    (x0, y0, r0), (x1, y1, r1) = got["dots"]
    assert (x0, y0) == (100, 400) and (x1, y1) == (200, 400)          # in the page's own pixels, under that shift
    assert r1 > r0                                                    # the lit cell is drawn larger


def test_the_button_is_not_shown_when_it_is_marked_hidden():
    """The layout rule gives the button's row a display of its own, which would undo `hidden`; a rule after
    it must put that back. (The headless browser check reads the computed style; this reads the sheet.)"""
    page = PAGE.read_text()
    sheet = re.sub(r"/\*.*?\*/", "", page[page.index("<style>"):page.index("</style>")], flags=re.S)
    assert sheet.index(".letout{display:flex") < sheet.index(".letout[hidden],.letout [hidden]{display:none}")
