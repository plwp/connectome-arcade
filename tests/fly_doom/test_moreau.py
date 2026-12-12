"""The splice of the fly model onto the worm model, and the trained net that reads the fly model."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

from dives.fly_doom import cyborg as G  # noqa: E402
from dives.fly_doom import eye_doom as D  # noqa: E402
from dives.fly_doom import eye_play as Y  # noqa: E402
from dives.fly_doom import moreau as M  # noqa: E402
from dives.fly_doom.game import LEFT, RIGHT, STAY  # noqa: E402

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


YT = _load("eye_play_tests_for_moreau", HERE / "test_eye_play.py")
ED, T = YT.ED, YT.T


class Game(YT.Game):
    def frame(self):
        return np.full((240, 320), self.t, np.uint8)


def _worm():
    """Six cells: two sensors a side, and a head motor neuron a side behind its own side's first sensor."""
    pools = {9: np.array([0]), 10: np.array([1]), 14: np.array([2]), 13: np.array([3]), 49: np.array([4]), 54: np.array([5])}
    return SimpleNamespace(net=T.Net(6, {0: (4,), 2: (5,)}), pools=pools)


def test_the_worm_s_cells_at_the_join_are_the_registered_ones():
    from dives.spiking import brains
    assert set(sum(M.SENSORS.values(), ())) == set(brains.WORM_STIM) and set(M.MOTORS.values()) <= set(brains.WORM_READ)
    assert all("L" == brains.WORM_STIM[c][0][-1] for c in M.SENSORS["left"]) and all("R" == brains.WORM_STIM[c][0][-1] for c in M.SENSORS["right"])
    assert set(M.ARMS) == {"chimera", "chimera_crossed", "chimera_scrambled"}
    assert M.ARMS["chimera_crossed"] == dict(wiring="real", cross=True) and M.ARMS["chimera_scrambled"]["wiring"] == "lateral"


def test_a_fly_spike_on_a_side_fires_that_side_s_worm_sensors_and_the_worm_s_motor_neurons_are_read():
    worm = _worm()
    splice = M.Splice(worm)
    splice.start(3)
    assert worm.net.resets == 1 and sorted(worm.net.unrested.tolist()) == [0, 1, 2, 3]
    # the worm's left motor neuron fired: with the registered read-out that is a step to the left, which
    # `eye_play.step` takes when the second count is the larger
    assert splice.slice(3, 0) == (0, 1)
    assert [k.tolist() for k in worm.net.kicks] == [[0, 1]]                      # once, however many fly spikes
    assert splice.slice(0, 2) == (1, 0) and splice.slice(0, 0) == (0, 0)
    assert worm.net.steps == [D.STEPS // D.SLICES] * 3
    assert splice.facts() == dict(fly_left=3, fly_right=2, worm_fired=4, worm_spikes=6)
    assert splice.step(RIGHT) == RIGHT
    splice.start(4)
    assert splice.facts() == dict(fly_left=0, fly_right=0, worm_fired=0, worm_spikes=0) and (worm.net._rfc[4:] == 7).all()
    crossed = M.Splice(_worm(), cross=True)
    crossed.start(3)
    assert crossed.slice(3, 0) == (1, 0) and crossed.facts()["fly_left"] == 3


def test_in_a_game_the_worm_stands_between_the_fly_s_escape_neurons_and_the_step():
    eyes, _ = ED.two_eyes()
    dims, n = YT._dims(eyes)
    pools = dict(left=np.array([n]), right=np.array([n + 1]))
    wired = {**{int(c): (n,) for c in dims["left"][0]}, **{int(c): (n + 1,) for c in dims["right"][0]}}
    plain = Y.play(T.Net(n + 2, wired), eyes, dims, pools, Game(1.0), [7])[0]
    assert plain["right"] >= 6 and plain["left"] == 0                              # a ball on the left: the fly alone steps right
    row = Y.play(T.Net(n + 2, wired), eyes, dims, pools, Game(1.0), [7], arm="chimera", relay=M.Splice(_worm()))[0]
    assert row["arm"] == "chimera" and row["fly_left"] == plain["spikes_left"] > 0 and row["fly_right"] == 0
    assert row["left"] >= 6 and row["right"] == 0 and row["spikes_right"] > 0 == row["spikes_left"]   # the worm's left motor neuron: a step left
    crossed = Y.play(T.Net(n + 2, wired), eyes, dims, pools, Game(1.0), [7], relay=M.Splice(_worm(), cross=True))[0]
    assert crossed["right"] == row["left"] and crossed["left"] == 0
    assert {k: v for k, v in plain.items()} == {k: row[k] if k in ("seed", "survived", "pulses", "hits", "goods", "events") else v for k, v in plain.items()}


def test_the_net_learns_which_cell_goes_with_which_step():
    rng = np.random.default_rng(0)
    steps = rng.choice(G.STEPS, 600)
    counts = rng.poisson(1.0, (600, 5))
    counts[np.arange(600), np.searchsorted(G.STEPS, steps)] += 6                   # cell 0 with LEFT, 1 with STAY, 2 with RIGHT
    net = G.Net.fit(counts[:400], steps[:400])
    assert net.agrees(counts[400:], steps[400:]) > 0.95
    assert [net.choose(np.array(c)) for c in ([9, 0, 0, 1, 1], [0, 9, 0, 1, 1], [0, 0, 9, 1, 1])] == [LEFT, STAY, RIGHT]
    assert G.STEPS == (LEFT, STAY, RIGHT) == (-1, 0, 1)


class Enc:
    """Stands in for the software reflex's eye: the screen's brightness says which side looms."""

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def __call__(self, frame):
        return (1.0, 0.0) if frame[0, 0] % 2 else (0.0, 1.0)


def test_the_reader_counts_four_tics_of_spikes_and_steps_as_the_reflex_or_as_its_net():
    reader = G.Reader(10, np.array([2, 5]))
    reader.enc = Enc()
    reader.start(1)
    assert reader.slice(4, 1, np.array([2, 2, 5, 7])) == (4, 1)                    # the read-out's counts pass through
    reader.slice(0, 0, np.array([5]))
    assert reader.step(STAY, np.full((2, 2), 1, np.uint8)) == RIGHT                # the reflex steps away from the left
    for t in range(2, 6):
        reader.slice(0, 0, np.array([2]))
        assert reader.step(STAY, np.full((2, 2), t, np.uint8)) == (RIGHT if t % 2 else LEFT)
    counts, said = reader.lesson()
    assert counts.tolist() == [[2, 2], [3, 2], [4, 2], [5, 2], [4, 0]] and said.tolist() == [RIGHT, LEFT, RIGHT, LEFT, RIGHT]
    assert reader.facts() == dict(agreed=1.0) and reader.enc.resets == 1

    class Always:
        def choose(self, counts):
            return LEFT

    own = G.Reader(10, np.array([2, 5]), Always())
    own.enc = Enc()
    own.start(1)
    assert [own.step(RIGHT, np.full((2, 2), t, np.uint8)) for t in range(4)] == [LEFT] * 4
    assert own.facts() == dict(agreed=0.5) and own.lesson()[1].tolist() == [LEFT, RIGHT, LEFT, RIGHT]   # the reflex's answers are kept, not the net's


def test_the_arms_differ_only_in_what_the_net_reads():
    assert G.ARMS == {"cyborg": dict(wiring="fly", reads="brain"), "cyborg_shuffled": dict(wiring="shuffled", reads="brain"),
                      "cyborg_retina": dict(wiring="fly", reads="retina")}
    assert G.READ == ("descending", "visual_projection") and (G.TEACHER_SEEDS, G.OWN_SEEDS) == ("1-30", "31-60")
    eyes, _ = ED.two_eyes()
    dims, _ = YT._dims(eyes)
    assert G.cells_read("retina", None, eyes, dims).tolist() == np.unique(Y.Sight(eyes, dims, 0).inputs()).tolist()


def test_an_answer_is_the_descending_neurons_spikes_by_type_and_side_with_the_fired_cells_left_out(monkeypatch):
    from dives.fly_doom import speak as S
    kind = np.array(["ORN_V", "ORN_V", "DNp01", "DNp01", "DNx", "", "Tm1"], dtype=object)
    side = np.array(["left", "right", "left", "right", "right", "left", "left"], dtype=object)
    out = np.array([2, 3, 4, 5])
    net = T.Net(7, {0: (2, 2, 4, 6, 5)})
    monkeypatch.setattr(S, "RATE_HZ", 10_000)                                      # every step
    monkeypatch.setattr(S, "ASK_MS", 4 * S.R.STEP_MS)
    count = S.ask(net, np.array([0]))
    assert count.tolist() == [0, 0, 8, 0, 4, 4, 4]
    got = S.answer(count, kind, side, out)
    assert got == dict(fired=4, out_fired=3, spikes=16, types={"DNp01": [8, 0], "DNx": [0, 4], "unnamed": [4, 0]},
                       words={"DNp01": S.WORDS["DNp01"]})
    assert list(got["types"]) == ["DNp01", "DNx", "unnamed"]
    assert S.alike(np.array([1.0, 0, 2]), np.array([2.0, 0, 4])) == 1.0 and S.alike(np.array([1.0, 0]), np.array([0, 3.0])) == 0.0
    assert S.alike(np.zeros(3), np.ones(3)) == 0.0
    monkeypatch.setattr(S, "QUESTIONS", {"smell": ("ORN_V",), "nothing": ("none",)})
    talk = S.interview(net, kind, side, out)
    assert talk["answers"]["smell"]["cells"] == 1 and talk["answers"]["smell"]["same_again"] == 1.0   # the left one only
    assert talk["answers"]["nothing"]["out_fired"] == 0 and talk["alike"]["smell"] == dict(smell=1.0, nothing=0.0)


def test_the_worm_s_answer_is_read_at_its_body_motor_neurons_only(monkeypatch):
    from dives.fly_doom import worm_says as W
    names = ["ASHL", "ASHR", "AVAL", "VA1", "DA2", "VB1", "DB3", "VAX", "AVM"]
    assert W.motor(names, W.BACK).tolist() == [3, 4] and W.motor(names, W.ON).tolist() == [5, 6]
    assert W.BACK == ("VA", "DA") and W.ON == ("VB", "DB") and W.RATES_HZ == (100, 200) and W.SHUFFLES == 20
    monkeypatch.setattr(W, "ASK_MS", 10)
    net = T.Net(9, {0: (2, 3, 3, 4, 5)})                                          # ASHL behind it: both backward cells, one forward
    count = W.ask(net, np.array([0, 1]), hz=1000)                                 # fired every millisecond
    assert count.tolist() == [0, 0, 10, 20, 10, 10, 0, 0, 0] and net.steps == [W.STEPS_PER_MS] * 10 and (net._rfc == 7).all()
    got = W.answer(count, np.array([3, 4]), np.array([5, 6]))
    assert got == dict(fired=4, back_hz=1500.0, on_hz=500.0, lean=10.0)           # (1500 - 500) / FULL_HZ
    monkeypatch.setattr(W, "QUESTIONS", {"pain": ("ASHL", "ASHR"), "touch": ("AVM",)})
    talk = W.interview(net, names, hz=1000)
    assert talk["pain"]["lean"] == 10.0 and talk["pain"]["leans"] == [10.0] * 20 and talk["pain"]["counts"] == (20 * count).tolist()
    assert (talk["pain"]["tripped"], talk["pain"]["back_more"]) == (20, 20) and len(W.SEEDS) == 20
    assert talk["touch"]["lean"] == 0.0 and talk["touch"]["fired"] == 0 and (talk["touch"]["tripped"], talk["touch"]["back_more"]) == (0, 0)


def test_a_shuffled_worm_keeps_every_sender_and_strength_and_deals_the_targets_again():
    from dives.fly_doom import worm_says as W
    rng = np.random.default_rng(0)
    worm = SimpleNamespace(names=[f"N{i}" for i in range(40)], pre=np.sort(rng.integers(0, 40, 300)), post=rng.integers(0, 40, 300),
                           signed_count=rng.integers(-3, 9, 300), chemical=rng.random(300) < 0.8)
    real, a, b = W.network(worm), W.network(worm, 0), W.network(worm, 1)
    assert real.n == a.n == 40 and sorted(real.w.tolist()) == sorted(a.w.tolist())
    assert (real._indptr == a._indptr).all() and sorted(real._post.tolist()) == sorted(a._post.tolist())
    assert (real._post != a._post).mean() > 0.9 and (a._post != b._post).any() and (a._post == W.network(worm, 0)._post).all()


def test_the_text_is_scored_by_two_word_lists_fixed_beforehand():
    V = _load("worm_voice_for_tests", HERE.parents[1] / "src" / "dives" / "fly_doom" / "worm_voice.py")
    assert not set(V.BACK_WORDS) & set(V.ON_WORDS) and len(V.BACK) == len(V.ON) == len(V.FRAMES) == len(V.ASKS) == 8
    assert not {"on", "off", "to", "from", "into"} & (set(V.BACK_WORDS) | set(V.ON_WORDS))     # no word that only joins others
    got = V.score(["I backed away. Away!", "It went forward, on and onward"])
    assert got == dict(words=10, back=30.0, on=20.0, lean=10.0, distinct=0.9)
    assert V.score(["He retreated."])["lean"] == 50.0 and V.score([""]) == dict(words=0, back=0.0, on=0.0, lean=0.0, distinct=0.0)
    assert V.by_chance(2.0, [0.0, 2.0, 3.5, -1.0]) == 2 and (V.LAYER, V.STRENGTH, V.ASKED_HZ) == (12, 0.4, "100") and V.STRENGTH in V.STRENGTHS and len(V.REAL_SEEDS) == 5


def test_the_live_worm_starts_every_poke_from_rest_and_reads_the_same_muscles(monkeypatch):
    pytest.importorskip("numba")
    from dives.fly_doom import worm_chat as C
    from dives.fly_doom import worm_says as W
    monkeypatch.setattr(C, "POKE_MS", 10)
    worm = C.Worm.__new__(C.Worm)
    worm.names = ["FLPL", "FLPR", "AVAL", "VA1", "DA2", "VB1", "DB3"]
    worm.index = {n: i for i, n in enumerate(worm.names)}
    worm.net = T.Net(7, {0: (2, 3, 3, 4, 5)})
    worm.back, worm.on, worm.rng = W.motor(worm.names, W.BACK), W.motor(worm.names, W.ON), np.random.default_rng(0)
    worm.inside, worm.touch = np.array([5]), np.array([0, 0, 0.002, 0, 0, 0, 0])   # one cell stands for the cells inside; AVAL for touch
    got = worm.live("touch on the nose (FLP)", hz=1000)
    assert (got["back_hz"], got["on_hz"], got["lean"], got["fired"]) == (1500.0, 500.0, 10.0, 4) and got["loud"][0] == ("VA1", 20)
    assert (got["inside_hz"], got["food"], got["touch_hz"], got["touch"]) == (1000.0, 10.0, 2.0, 0.02)
    assert worm.live("touch on the nose (FLP)")["hz"] == 100 and C.POKE_HZ["warmth (AFD)"] == 200             # each sense at its own rate
    assert worm.net.resets == 2 and (worm.net._rfc == 7).all() and worm.net.steps == [W.STEPS_PER_MS] * 20
    quiet = worm.live(None)
    assert (quiet["lean"], quiet["fired"], quiet["loud"], quiet["poke"]) == (0.0, 0, [], None)
    assert C.ASK == "What do you do now?" and "worm" in C.ROLE and set(C.POKE_HZ) == set(W.QUESTIONS) and set(C.POKE_HZ.values()) == set(W.RATES_HZ)
    page = C.PAGE.read_text()
    assert all(f'"{q}"' in page for q in W.QUESTIONS)                              # every sense can be poked from the page
    import re
    assert not re.search(r"\b(pain|painful|hurt|hurts|suffer|suffering|agony)\b", page.lower()) and 'id="hard"' not in page    # no way to say it hurts; no choice of how hard
    monkeypatch.setattr(C, "POKE_MS", 40)
    binned = worm.live("touch on the nose (FLP)", hz=1000)
    assert len(binned["bins"]) == 2 and binned["bins"][0]["who"] == [0, 1, 2, 3, 4, 5] and binned["bins"][0]["back_hz"] == 1500.0
    assert binned["back_hz"] == 1500.0 and got["bins"] == []


def test_the_page_is_told_how_the_worm_is_rigged(tmp_path):
    pytest.importorskip("numba")
    from dives.fly_doom import worm_chat as C
    from dives.fly_doom import worm_says as W
    from dives.fly_doom import worm_voice as V
    soma = tmp_path / "soma.csv"
    soma.write_text("# places\nname,x,y,z\nFLPL,1,-100,10\nVA1,0,300,-10\nAVM,0,100,0\n")
    assert C.places(["FLPL", "VA1", "AVM", "XX"], soma) == [[0.0, 1.0], [1.0, -1.0], [0.5, 0.0], None]
    worm = C.Worm.__new__(C.Worm)
    worm.names = sorted({c for cells in W.QUESTIONS.values() for c in cells} | {"VA1", "DA2", "VB1", "DB3"})
    worm.index = {n: i for i, n in enumerate(worm.names)}
    worm.back, worm.on = W.motor(worm.names, W.BACK), W.motor(worm.names, W.ON)
    worm.inside, worm.touch = np.array([3]), np.linspace(0, 0.1, len(worm.names))
    soma.write_text("name,x,y,z\n" + "".join(f"{n},0,{k},0\n" for k, n in enumerate(worm.names)) + "ZZ,0,99,5\nYY,0,0,-5\n")
    rig = C.rig(worm, soma)
    assert [worm.names[i] for i in rig["pokes"]["touch on the nose (FLP)"]] == ["FLPL", "FLPR"] and len(rig["places"]) == len(worm.names)
    assert (rig["layer"], rig["strength"], rig["ask"], rig["pairs"]) == (V.LAYER, V.STRENGTH, C.ASK, 64) and rig["role"] == C.ROLE
    assert [worm.names[i] for i in rig["back"]] == ["DA2", "VA1"] and rig["frames"] == [V.FRAMES[0]] and rig["poke_hz"] == C.POKE_HZ
    assert rig["inside"] == [3] and rig["touch"][0] == [worm.names[-1], 0.1] and len(rig["touch"]) == 6 and rig["touch_gain"] == C.TOUCH_GAIN == 0.5
    from dives.fly_doom.worm_topics import TOPICS
    assert np.load(C.DIRECTIONS).shape[0] == len(TOPICS) and np.allclose(np.linalg.norm(np.load(C.DIRECTIONS), axis=1), 1, atol=1e-4)
    assert C.SOMA.exists() and C.PAGE.exists()                                     # both are in the repository


def test_the_worm_s_turn_is_read_at_its_head_motor_neurons_and_its_lean_is_unchanged(monkeypatch):
    from dives.fly_doom import worm_says as W
    from dives.fly_doom import worm_turn as U
    names = ["AWAL", "AWAR", "SMDDL", "RMDR", "VA1", "VB1", "SMBDL", "RMEL", "ASHL", "ASHR"]
    assert U.head(names).tolist() == [2, 3] and U.HEAD == ("SMD", "RMD")           # not SMB, not RME
    monkeypatch.setattr(W, "ASK_MS", 10)
    monkeypatch.setattr(W, "QUESTIONS", {"smell": ("AWAL", "AWAR"), "pain": ("ASHL", "ASHR")})
    net = T.Net(10, {0: (2, 2, 3), 8: (4, 4, 5)})                                  # the smell reaches the head only, pain the body only
    talk = U.interview(net, names, hz=1000)
    assert (talk["smell"]["head_hz"], talk["smell"]["turn"], talk["smell"]["lean"]) == (1500.0, 15.0, 0.0)
    assert (talk["pain"]["head_hz"], talk["pain"]["turn"], talk["pain"]["lean"]) == (0.0, 0.0, 10.0)
    assert (talk["smell"]["head_reached"], talk["smell"]["body_reached"], talk["pain"]["head_reached"]) == (20, 0, 0)
    assert talk["smell"]["turns"] == [15.0] * 20 and talk["pain"]["leans"] == [10.0] * 20


def test_the_second_scale_counts_turning_words_less_straight_ones_and_keeps_the_first():
    import importlib.util
    spec = importlib.util.find_spec("dives.fly_doom.worm_voice2")
    assert spec is not None
    from dives.fly_doom import worm_voice as V
    from dives.fly_doom import worm_voice2 as V2
    texts = ["It turned and veered away.", "It kept straight on, then swerved back."]      # 12 words: 3 turning, 1 straight
    got = V2.score(texts)
    assert (got["turn_words"], got["straight_words"], got["turn"]) == (25.0, 8.33, 16.67)
    assert {k: got[k] for k in V.score(texts)} == V.score(texts)
    assert not set(V2.TURN_WORDS) & set(V2.STRAIGHT_WORDS) and not (set(V2.TURN_WORDS) | set(V2.STRAIGHT_WORDS)) & (set(V.BACK_WORDS) | set(V.ON_WORDS))
    assert V2.ASKED_HZ == "200" and len(V2.TURN) == len(V2.STRAIGHT) == len(V.BACK)


def test_the_second_direction_has_the_first_taken_out_of_it():
    from dives.fly_doom import worm_voice2 as V2
    first = np.array([1.0, 0.0, 0.0])
    rest, alike = V2.apart(np.array([3.0, 4.0, 0.0]), first)
    assert rest.tolist() == [0.0, 1.0, 0.0] and round(alike, 3) == 0.6


def test_noticing_is_read_at_the_first_sensory_interneurons_and_the_lean_is_unchanged(monkeypatch):
    from dives.fly_doom import worm_notice as N
    from dives.fly_doom import worm_says as W
    names = ["AWAL", "AWAR", "AIYL", "AIZR", "VA1", "VB1", "AIML", "AIBR", "ASHL", "ASHR", "AIAL"]
    assert N.inside(names).tolist() == [2, 3, 7, 10] and N.INSIDE == ("AIA", "AIB", "AIY", "AIZ")      # not AIM
    monkeypatch.setattr(W, "ASK_MS", 10)
    monkeypatch.setattr(W, "QUESTIONS", {"smell": ("AWAL", "AWAR"), "pain": ("ASHL", "ASHR")})
    net = T.Net(11, {0: (2, 2, 3, 7), 8: (4, 4, 5)})                               # the smell stays inside; pain reaches the body
    talk = N.interview(net, names, hz=1000)
    assert (talk["smell"]["inside_hz"], talk["smell"]["notice"], talk["smell"]["lean"]) == (1000.0, 10.0, 0.0)
    assert (talk["pain"]["inside_hz"], talk["pain"]["notice"], talk["pain"]["lean"]) == (0.0, 0.0, 10.0)
    assert (talk["smell"]["inside_reached"], talk["pain"]["inside_reached"]) == (20, 0)


def test_the_noticing_scale_counts_its_words_and_keeps_the_first_scale():
    from dives.fly_doom import worm_says as W
    from dives.fly_doom import worm_voice as V
    from dives.fly_doom import worm_voice3 as V3
    texts = ["It sniffed the air and backed away.", "It found food."]                      # 10 words: sniffed, food
    got = V3.score(texts)
    assert got["notice"] == 20.0 and {k: got[k] for k in V.score(texts)} == V.score(texts)
    assert not set(V3.NOTICE_WORDS) & (set(V.BACK_WORDS) | set(V.ON_WORDS))
    assert len(V3.NOTICE) == len(V.BACK) and V3.OTHER == V.BACK + V.ON and V3.OWN == W.SHUFFLES + 1 and V3.ASKED_HZ == ("100", "200")


def test_the_map_s_directions_are_where_answers_differ_most_once_the_ask_is_taken_out():
    from dives.fly_doom import worm_map as M
    rng = np.random.default_rng(0)
    groups = np.repeat([0, 1], 50)
    rows = np.zeros((100, 4))
    rows[:, 0] = np.where(groups == 0, 100.0, -100.0)                 # which ask: the largest difference, and not to be found
    rows[:, 1] = rng.normal(0, 3, 100)
    rows[:, 2] = rng.normal(0, 1, 100)
    axes, share, along = M.directions(rows, groups, 2)
    assert abs(axes[0, 1]) > 0.99 and abs(axes[1, 2]) > 0.99 and abs(axes[0, 0]) < 1e-9
    assert share[0] > share[1] and along.shape == (100, 2) and np.allclose(np.linalg.norm(axes, axis=1), 1)


def test_the_map_names_a_push_by_the_words_it_brings_out():
    from dives.fly_doom import worm_map as M
    plain = ["the mouse runs to the hole"] * 10
    pushed = ["the mouse sleeps in the hole"] * 5 + ["the mouse dreams once"]
    assert M.telling(pushed, plain, 2) == ["in", "sleeps"]            # a tie, in letter order; "dreams" and "once" are seen under three times


def test_a_topic_s_direction_is_its_mean_less_the_mean_of_the_others_and_its_words_are_its_own():
    from dives.fly_doom import worm_topics as P
    got = P.apiece(np.array([[3.0, 0.0], [0.0, 0.0], [0.0, 3.0]]))
    assert np.allclose(got[0], np.array([3.0, -1.5]) / np.hypot(3, 1.5)) and np.allclose(np.linalg.norm(got, axis=1), 1)
    assert P.rate(["It smells a scent.", "It runs"], "smell smells scent") == 33.33
    lists = [set(words.split()) for _, words in P.TOPICS.values()]
    assert all(len(w) == 10 for w in lists) and sum(len(w) for w in lists) == len(set().union(*lists))    # no word in two topics
    assert P.GATE == P.SIZES[0] and len(P.TOPICS) == 9


def test_a_sense_s_drive_is_the_rate_of_the_cells_its_sensory_neurons_connect_to_and_never_a_poked_cell():
    from dives.fly_doom import worm_says as W
    from dives.fly_doom import worm_senses as S
    names = ["AWAL", "ASEL", "AIYL", "AIZL", "ALML", "AVAL"]
    pre, post = np.array([0, 0, 1, 0, 4, 0]), np.array([2, 3, 2, 1, 5, 5])
    count, chemical = np.array([3, 1, 2, 9, 4, 5]), np.array([True, True, True, True, True, False])
    weigh = S.weights(names, pre, post, count, chemical, left_out={"AWAL", "ASEL", "ALML"})
    smell, taste, touch = (list(S.SENSES).index(s) for s in ("smell", "taste", "touch"))
    assert weigh[smell].tolist() == [0, 0, 0.75, 0.25, 0, 0]          # not ASEL (a poked cell), not AVAL (a gap junction)
    assert weigh[taste].tolist() == [0, 0, 1, 0, 0, 0] and weigh[touch].tolist() == [0, 0, 0, 0, 0, 1]
    fired = np.array([99, 99, 20, 0, 99, 0])                           # in half a second: AIYL at 40 Hz
    got = S.drives(fired, weigh)
    assert (got[smell], got[taste], got[touch]) == (0.3, 0.4, 0.0)      # the smell's poke drives taste too, through the shared cell
    assert S.drives(fired * 100, weigh)[taste] == 1.0
    assert set(S.MEANT) == set(W.QUESTIONS) and set(filter(None, S.MEANT.values())) == set(S.SENSES) and "pain" not in S.SENSES


def test_the_four_senses_push_together_no_harder_than_one_full_push():
    from dives.fly_doom import worm_voice4 as V4
    from dives.fly_doom.worm_senses import SENSES
    axes = {s: np.eye(4)[k] for k, s in enumerate(SENSES)}
    none = dict.fromkeys(SENSES, 0.0)
    assert V4.mix(none, axes) is None
    assert V4.mix(dict(none, smell=0.3), axes).tolist() == [0.3, 0, 0, 0]
    both = V4.mix(dict(none, taste=1.0, warmth=1.0), axes)
    assert np.allclose(both, [0, 0.5 ** 0.5, 0.5 ** 0.5, 0])
    got = V4.score(["It smells salt and feels a touch.", "It is warm."])               # 10 words
    assert (got["smell"], got["taste"], got["warmth"], got["touch"], got["chemical"], got["contact"]) == (10.0, 10.0, 10.0, 10.0, 30.0, 10.0)
    assert set(sum(V4.KINDS.values(), ())) == set(SENSES) and "pain" not in got
