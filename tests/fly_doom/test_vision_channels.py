"""The software eye and the channel map."""

import pytest

np = pytest.importorskip("numpy")

from dives.fly_doom import channels, vision  # noqa: E402


def disc(cx, radius, size=(240, 320)):
    y, x = np.mgrid[: size[0], : size[1]]
    return np.where((x - cx) ** 2 + (y - 120) ** 2 < radius ** 2, 255, 60).astype(np.uint8)


def total(frames):
    enc = vision.LoomEncoder()
    left = right = 0.0
    for f in frames:
        a, b = enc(f)
        left, right = left + a, right + b
    return left, right


def test_static_scene_has_no_looming():
    assert total([disc(80, 30)] * 10) == (0.0, 0.0)


def test_expanding_disc_looms_on_its_own_side():
    left, right = total([disc(80, r) for r in range(10, 70, 6)])
    assert left > 10 * max(right, 1e-9)
    left, right = total([disc(240, r) for r in range(10, 70, 6)])
    assert right > 10 * max(left, 1e-9)


def test_looming_unit_prefers_expansion_to_drift_and_ignores_shrinking():
    grow, _ = total([disc(80, r) for r in range(10, 70, 6)])
    drift = sum(total([disc(cx, 40) for cx in range(40, 140, 10)]))
    shrink = sum(total([disc(80, r) for r in range(70, 10, -6)]))
    dark = sum(total([np.where(disc(80, r) > 100, 10, 120).astype(np.uint8) for r in range(10, 70, 6)]))
    assert grow > 3 * drift
    assert shrink < 0.01 * grow
    assert dark > 0          # a dark approaching object also registers


def test_channel_map_is_usable_and_symmetric():
    used = [c.channel for c in channels.CHANNEL_MAP]
    assert len(set(used)) == len(used)
    assert not set(used) & channels.UNUSABLE
    sides = {}
    for c in channels.CHANNEL_MAP:
        sides.setdefault((c.role, c.cell_types), set()).add(c.side)
    assert all(s == {"left", "right"} for s in sides.values())
    for left, right in channels.DECODERS.values():
        assert len(left) == len(right)
        names = {c.channel: c for c in channels.CHANNEL_MAP}
        assert all(names[c].side == "left" and names[c].role == "read" for c in left)
        assert all(names[c].side == "right" and names[c].role == "read" for c in right)


def test_the_exploration_channels_are_read_only_and_the_escape_read_out_steps_away():
    extra = channels.EXPLORE_MAP
    assert [(c.channel, c.role, c.side, c.cell_types) for c in extra] == [
        (17, "read", "left", ("DNp02", "DNp03", "DNp04", "DNp05", "DNp11")), (22, "read", "right", ("DNp02", "DNp03", "DNp04", "DNp05", "DNp11"))]
    assert not {c.channel for c in extra} & ({c.channel for c in channels.CHANNEL_MAP} | channels.UNUSABLE)
    assert not set(channels.EXPLORE_DECODERS) & set(channels.DECODERS)
    left, right = channels.EXPLORE_DECODERS["escape"]                # (channels that vote left, channels that vote right)
    assert (left, right) == ((22,), (17,)) and channels.EXPLORE_DECODERS["escape_swapped"] == (right, left)
