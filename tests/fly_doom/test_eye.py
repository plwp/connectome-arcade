"""The map from a picture to the fly's eye columns, on an eye made by hand."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from dives.fly_doom import eye as E  # noqa: E402

THETA = np.arange(-40, 41, 10)          # degrees towards the back of the eye, one column each
PHI = np.arange(-30, 31, 10)            # degrees up
STEP = {"a": (1, 0), "b": (-1, 0), "c": (0, 1), "d": (0, -1)}      # preferred direction, in columns (back, up)


def _frame(mirror: bool):
    """Three unit vectors at right angles, none along an axis: out of the eye, towards its back, up."""
    pole = np.array([2.0, 1.0, -1.0]) / np.sqrt(6)
    up = np.array([1.0, -1.0, 1.0]) / np.sqrt(3)
    back = np.cross(up, pole)
    return pole, (-back if mirror else back), up


def hand_made(drop=(), extra_l1=False, tm1_to_mi1=()):
    """A connectome with two eyes of 9 x 7 columns on spheres, wired the way `eye.build` reads it."""
    kind, side, at, edges = [], [], [], []

    def cell(name, where, s):
        kind.append(name), side.append(s), at.append(where)
        return len(kind) - 1

    made = {}
    for s, centre, radius in (("right", np.array([300.0, 50.0, 80.0]), 100.0), ("left", np.array([-200.0, 40.0, 90.0]), 90.0)):
        pole, back, up = _frame(mirror=s == "left")
        grid = {}
        for i, th in enumerate(np.radians(THETA)):
            for j, ph in enumerate(np.radians(PHI)):
                p = centre + radius * (np.cos(ph) * np.cos(th) * pole + np.cos(ph) * np.sin(th) * back + np.sin(ph) * up)
                c = dict(at=p, theta=THETA[i], phi=PHI[j])
                for name in ("Mi1", "L1", "L2", "Tm1", "Mi9", "Mi4"):
                    if (name, i, j) not in drop:
                        c[name] = cell(name, p + (0 if name in ("Mi1", "Mi9", "Mi4") else 500.0), s)      # only these markers sit on the dome
                c["R"] = [cell("R1-6", p + 900.0, s) for _ in range(3)]
                for t in ("T4", "T5"):
                    for letter in STEP:
                        c[t + letter] = cell(t + letter, p + 30.0, s)
                grid[i, j] = c
        for (i, j), c in grid.items():
            if "L1" in c:
                edges.append((c["L1"], c["Mi1"], 5))
                if (i + 1, j) in grid:
                    edges.append((c["L1"], grid[i + 1, j]["Mi1"], 1))          # a little to a neighbour: the favourite decides
                for r in c["R"]:
                    edges.append((r, c["L1"], 4))
            if "L2" in c:
                for r in c["R"]:
                    edges.append((r, c["L2"], 4))
                if (i, j + 1) in grid:
                    edges.append((grid[i, j + 1]["R"][0], c["L2"], 3))         # one receptor from next door
                if "Tm1" in c:
                    edges.append((c["L2"], c["Tm1"], 6))
            for (place, there, a_to_b, b_to_a) in tm1_to_mi1:      # a Tm1 and an Mi1 that share a few synapses
                if (i, j) == place and "Tm1" in c:
                    edges.append((c["Tm1"], grid[there]["Mi1"], a_to_b))
                    edges.append((grid[there]["Mi1"], c["Tm1"], b_to_a))
            for letter, (di, dj) in STEP.items():
                edges.append((c["Mi1"], c["T4" + letter], 10))
                if (i - di, j - dj) in grid and (i + di, j + dj) in grid:
                    lead, trail = grid[i - di, j - dj], grid[i + di, j + dj]   # Mi9 where its motion comes from, Mi4 where it goes
                    if "Mi9" in lead and "Mi4" in trail:
                        edges.append((lead["Mi9"], c["T4" + letter], 3))
                        edges.append((trail["Mi4"], c["T4" + letter], -3))     # inhibitory: the sign must not matter
                if "Tm1" in c:
                    edges.append((c["Tm1"], c["T5" + letter], 8))
        if extra_l1 and s == "right":
            spare = cell("L1", grid[0, 0]["at"] + 500.0, s)
            edges.append((spare, grid[0, 0]["Mi1"], 9))
        made[s] = grid
    pre, post, weight = (np.array(x) for x in zip(*edges))
    con = SimpleNamespace(n=len(kind), pre=pre, post=post, weight=weight, root_ids=np.arange(len(kind)) + 1000)
    return (con, np.array(kind, dtype=object), np.array(side, dtype=object), np.array(at)), made


def by_column(eye, grid):
    """The hand-made column behind each of the eye's columns."""
    where = {c["Mi1"]: c for c in grid.values()}
    return [where[int(m)] for m in eye.mi1]


def test_each_cell_is_put_in_its_own_column():
    table, made = hand_made()
    for s in E.SIDES:
        eye = E.build(s, table)
        cols = by_column(eye, made[s])
        assert eye.side == s and eye.columns == 63 == len(set(eye.mi1.tolist()))
        assert eye.l1.tolist() == [c["L1"] for c in cols] and eye.l2.tolist() == [c["L2"] for c in cols]
        assert eye.tm1.tolist() == [c["Tm1"] for c in cols]
        assert [sorted(r.tolist()) for r in eye.receptors] == [c["R"] for c in cols]
        for t, cells, columns in (("T4", eye.t4, eye.t4_column), ("T5", eye.t5, eye.t5_column)):
            assert sorted(cells) == [t + x for x in "abcd"]
            for name in cells:
                assert len(cells[name]) == 63
                assert [cols[k][name] for k in columns[name]] == cells[name].tolist()


def test_each_column_looks_where_it_sits_on_the_dome_and_the_eyes_mirror_each_other():
    table, made = hand_made()
    right, left = E.build("right", table), E.build("left", table)
    for eye, sign in ((right, 1), (left, -1)):
        cols = by_column(eye, made[eye.side])
        assert eye.elevation == pytest.approx([c["phi"] for c in cols], abs=1e-6)
        assert eye.azimuth == pytest.approx([sign * (E.EYE_CENTRE + c["theta"]) for c in cols], abs=1e-6)
        radius = 100.0 if eye.side == "right" else 90.0
        assert eye.fit["radius_um"] == pytest.approx(radius, abs=0.1) and eye.fit["residual_um"] == 0.0
        # the sheet: micrometres towards the back and up, from the dome's centre
        assert eye.sheet[:, 0] == pytest.approx([radius * np.cos(np.radians(c["phi"])) * np.sin(np.radians(c["theta"])) for c in cols], abs=1e-6)
        assert eye.sheet[:, 1] == pytest.approx([radius * np.sin(np.radians(c["phi"])) for c in cols], abs=1e-6)
        assert eye.fit["a_against_b"] == pytest.approx(-1, abs=0.01) and eye.fit["c_against_d"] == pytest.approx(-1, abs=0.01)
        assert abs(eye.fit["a_against_c"]) < 0.05
        back, up = eye.fit["offsets_um"]["T4a"], eye.fit["offsets_um"]["T4c"]
        assert back[0] > 10 and abs(back[1]) < 1 and up[1] > 10 and abs(up[0]) < 1        # T4a points back, T4c up
        assert eye.fit["offsets_um"]["T4b"][0] < -10 and eye.fit["offsets_um"]["T4d"][1] < -10
        assert set(eye.fit["agreement"].values()) <= {1.0, 0.99, 0.98} and eye.fit["cells"] == {"T4a": 49, "T4b": 49, "T4c": 45, "T4d": 45}
    assert right.fit["handed"] == -left.fit["handed"] and abs(right.fit["handed"]) == 1.0
    assert (right.azimuth > 0).all() and (left.azimuth < 0).all()


def test_a_column_with_a_cell_missing_says_so_and_two_claimants_do_not_both_get_it():
    table, made = hand_made(drop={("L1", 4, 3), ("Tm1", 2, 2)}, extra_l1=True)
    eye = E.build("right", table)
    cols = by_column(eye, made["right"])
    k = next(n for n, c in enumerate(cols) if c["theta"] == 0 and c["phi"] == 0)             # grid place (4, 3)
    assert eye.l1[k] == -1 and len(eye.receptors[k]) == 0 and eye.l2[k] == -1                # no L1: its receptors cannot be placed
    assert (eye.l1 >= 0).sum() == 62 and (eye.l2 >= 0).sum() == 61                           # the other gap: see the last lines
    m = next(n for n, c in enumerate(cols) if c["theta"] == -20 and c["phi"] == -10)         # grid place (2, 2)
    assert eye.tm1[m] == -1 and eye.tm1[k] == -1 and (eye.tm1 >= 0).sum() == 60             # and no L2: no Tm1 either
    assert all(m not in eye.t5_column[name] and len(eye.t5[name]) == 60 for name in eye.t5)
    # the homeless L2 shares one receptor with the column above and claims it: the column keeps its own
    above = next(n for n, c in enumerate(cols) if c["theta"] == 0 and c["phi"] == 10)
    assert eye.l2[above] == cols[above]["L2"] and eye.tm1[above] == cols[above]["Tm1"] and len(eye.receptors[above]) == 3
    first = next(n for n, c in enumerate(cols) if c["theta"] == -40 and c["phi"] == -30)
    spare = int(np.flatnonzero((table[1] == "L1") & (table[2] == "right"))[-1])              # the extra L1, made last on the right
    assert eye.l1[first] == spare != cols[first]["L1"] and len(eye.receptors[first]) == 0    # nine synapses beat five; its receptors follow the loser nowhere
    assert eye.l2[first] == -1 and eye.tm1[first] == -1                                      # so nothing downstream of them is placed
    assert all(len(eye.t4[name]) == 63 for name in eye.t4)


def test_an_eye_with_a_whole_kind_of_cell_missing_is_still_mapped():
    table, made = hand_made(drop={("Tm1", i, j) for i in range(9) for j in range(7)})
    eye = E.build("right", table)
    assert eye.columns == 63 and (eye.tm1 == -1).all() and (eye.l2 >= 0).all()
    assert all(len(eye.t5[name]) == 0 and len(eye.t5_column[name]) == 0 for name in eye.t5) and len(eye.t4["T4a"]) == 63
    none = np.zeros(6, bool)
    assert E.favourite(np.array([0]), np.array([1]), np.array([3]), none, none, 6).tolist() == [-1] * 6
    who, size = E.favourite(np.array([0]), np.array([1]), np.array([3]), none, none, 6, strength=True)
    assert who.tolist() == [-1] * 6 and size.tolist() == [0] * 6


def test_a_tm1_whose_l2_has_no_place_goes_to_the_mi1_it_shares_most_with():
    # column (4, 3) loses its L2: its Tm1 shares 2 + 2 synapses with its own Mi1 and 3 with the next column's
    # column (2, 2) keeps its L2: its Tm1's pull towards another Mi1, however strong, does not move it
    # column (6, 1) loses its L2 and its Tm1 points at column (6, 2), which has a Tm1 of its own through an L2
    # column (1, 5) loses its L1, so its receptors have no place and its L2, though there, cannot hold the column
    # (the one receptor it hears from next door points it at a column that has an L2 of its own): the Tm1 that
    # L2 drives goes by its Mi1 too. Most of the real left eye's mended Tm1 cells are of this kind.
    links = (((4, 3), (4, 3), 2, 2), ((4, 3), (5, 3), 3, 0), ((2, 2), (3, 2), 50, 50), ((6, 1), (6, 2), 9, 9), ((1, 5), (1, 5), 1, 1))
    table, made = hand_made(drop={("L2", 4, 3), ("L2", 6, 1), ("L1", 1, 5)}, tm1_to_mi1=links)
    for side in ("right", "left"):                    # the left eye is the one this mends in the real data
        eye = E.build(side, table)
        cols = by_column(eye, made[side])
        at = lambda th, ph: next(n for n, c in enumerate(cols) if c["theta"] == th and c["phi"] == ph)
        assert eye.l2[at(0, 0)] == -1 and eye.tm1[at(0, 0)] == cols[at(0, 0)]["Tm1"]             # two and two beat three
        assert eye.tm1[at(-20, -10)] == cols[at(-20, -10)]["Tm1"] and eye.tm1[at(-10, -10)] == cols[at(-10, -10)]["Tm1"]
        assert eye.tm1[at(20, -10)] == cols[at(20, -10)]["Tm1"] and eye.tm1[at(20, -20)] == -1   # the L2 route holds its column
        lost = at(THETA[1], PHI[5])
        assert eye.l1[lost] == -1 and eye.l2[lost] == -1 and "L2" in cols[lost] and eye.tm1[lost] == cols[lost]["Tm1"]
        assert eye.fit["tm1_by_mi1"] == 2 and (eye.tm1 >= 0).sum() == 62
        assert all(len(eye.t5[name]) == 62 for name in eye.t5)
    plain = E.build("right", hand_made()[0])
    assert plain.fit["tm1_by_mi1"] == 0
    pre, post, w = np.array([0, 0, 0, 1]), np.array([2, 2, 3, 3]), np.array([2, 2, 3, 1])
    src, dst = np.array([1, 1, 0, 0], bool), np.array([0, 0, 1, 1], bool)
    assert E.favourite(pre, post, w, src, dst, 4).tolist() == [3, 3, -1, -1]
    who, size = E.favourite(pre, post, w, src, dst, 4, strength=True, merge=True)
    assert who.tolist() == [2, 3, -1, -1] and size.tolist() == [4, 1, 0, 0]


def test_favourite_is_the_strongest_partner_of_the_named_kind():
    pre, post, w = np.array([0, 0, 0, 1, 1, 2]), np.array([3, 4, 5, 3, 4, 5]), np.array([2, -7, 9, 4, 4, 1])
    src, dst = np.array([1, 1, 0, 0, 0, 0], bool), np.array([0, 0, 0, 1, 1, 0], bool)
    assert E.favourite(pre, post, w, src, dst, 6).tolist() == [4, 3, -1, -1, -1, -1]        # by size, sign aside; a tie goes to the lower number
    assert E.favourite(post, pre, w, dst, src, 6).tolist() == [-1, -1, -1, 1, 0, -1]        # roles exchanged: the strongest input
    who, size = E.favourite(pre, post, w, src, dst, 6, strength=True)
    assert who.tolist() == [4, 3, -1, -1, -1, -1] and size.tolist() == [7, 4, 0, 0, 0, 0]


def test_sphere_and_centroids():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(40, 3))
    points = np.array([5.0, -3.0, 2.0]) + 7.5 * d / np.linalg.norm(d, axis=1, keepdims=True)
    centre, radius = E.sphere(points)
    assert centre == pytest.approx([5.0, -3.0, 2.0]) and radius == pytest.approx(7.5)
    where = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 8.0], [9.0, 9.0]])
    pre, post, w = np.array([0, 1, 2, 2, 3]), np.array([3, 3, 3, 0, 3]), np.array([1, -3, 4, 5, 2])
    got = E.centroids(pre, post, w, np.array([1, 1, 1, 0], bool), np.array([0, 0, 0, 1], bool), where)
    assert list(got) == [3] and got[3] == pytest.approx([12 / 8, 32 / 8])


def test_a_game_frame_is_seen_through_the_columns_that_look_at_it():
    frame = np.zeros((60, 120), np.uint8)
    frame[:, 60:] = 255                    # bright on the right half
    frame[:30, :60] = 102                  # dim top left
    picture = E.from_frame(frame, width_deg=120.0)             # so 60 degrees tall
    eye = SimpleNamespace(azimuth=np.array([30.0, -30.0, -30.0, 61.0, 0.0, -59.9, 10.0]),
                          elevation=np.array([0.0, 15.0, -15.0, 0.0, 31.0, 29.9, -29.9]))
    assert E.see(eye, picture).tolist() == pytest.approx([1.0, 0.4, 0.0, 0.0, 0.0, 0.4, 1.0])
    assert E.see(eye, lambda az, el: az / 30.0).tolist() == pytest.approx([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1 / 3])      # held to 0..1


def test_the_cell_table_is_read_from_the_archive(monkeypatch, tmp_path):
    con = SimpleNamespace(n=3, root_ids=np.array([70, 50, 60]), pre=np.array([0]), post=np.array([1]), weight=np.array([1]))
    (tmp_path / "cells.tsv").write_text("root_id\tcell_type\themibrain_type\tside\tpos_x\tpos_y\tpos_z\n"
                                        "50\tMi1\t\tright\t1000\t2000\t100\n"
                                        "60\t\tLC4\tleft\t250\t500\t25\n"
                                        "99\tL1\t\tright\t1\t1\t1\n")
    monkeypatch.setattr(E.C, "load_connectome", lambda: con)
    monkeypatch.setattr(E.C, "archive", lambda: tmp_path)
    monkeypatch.setattr(E.C, "ANNOTATIONS", "cells.tsv")
    got, kind, side, at = E._table()
    assert got is con and kind.tolist() == ["", "Mi1", "LC4"] and side.tolist() == ["", "right", "left"]
    assert at.tolist() == [[0, 0, 0], [4.0, 8.0, 4.0], [1.0, 2.0, 1.0]]                    # micrometres: 4, 4 and 40 nm a unit
