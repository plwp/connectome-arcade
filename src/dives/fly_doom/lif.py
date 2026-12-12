"""Leaky integrate-and-fire network on a signed synapse-count matrix, after Shiu et al. 2024.

The equations and default parameters are those of the published model
(github.com/philshiu/Drosophila_brain_model, model.py), not ours:

    dv/dt = (v_0 - v + g) / t_mbr          (held during the refractory period)
    dg/dt = -g / tau                        (held during the refractory period)
    spike when v > v_th; then v = v_rst, g = 0, refractory for t_rfc
    a presynaptic spike adds w_syn x (signed synapse count) to the target's g after t_dly

Differences from the published code, each stated in the dive README:

- plain numpy instead of Brian2; the two linear equations are advanced with their exact solution
  over one step, so the step size only limits spike timing and the delay;
- the step is 0.2 ms (published: 0.1 ms), which is five samples of the Cortical Labs 25 kHz clock
  and still divides the 1.8 ms delay and the 2.2 ms refractory period exactly;
- stimulation is a pulse on a schedule, the same instant for every neuron in a pool, where the
  published model gives each input neuron its own Poisson events. The event has the published weight
  (w_syn x f_poi = 68.75 mV). As in the published model, input neurons have no refractory period.

Two things the runs before amendment 6 did differently from the published model, neither intended, both
found in review after those runs. `RUN1` holds them so those runs can be reproduced (`FLY_MODEL=run1`):

- an input event was added to g, where the published PoissonInput adds it to v (`stim_to`);
- synaptic input arriving while its target was refractory was added to g and acted once the period
  ended. The published g is `(unless refractory)`, which Brian2 makes read-only to incoming synapses
  for that time, so there the input is discarded (`refractory_input`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Params:
    v_0: float = -52.0     # resting potential, mV
    v_rst: float = -52.0   # reset potential, mV
    v_th: float = -45.0    # spike threshold, mV
    t_mbr: float = 20.0    # membrane time constant, ms
    tau: float = 5.0       # synaptic time constant, ms
    t_rfc: float = 2.2     # refractory period, ms
    t_dly: float = 1.8     # synaptic delay, ms
    w_syn: float = 0.275   # mV per synapse
    f_poi: float = 250.0   # scale of an input event, in synapses
    dt: float = 0.2        # step, ms (published model: 0.1)
    refractory_input: str = "discard"   # published; "keep" is what the runs before amendment 6 did
    stim_to: str = "v"                  # published PoissonInput target; "g" is what those runs did

    def __post_init__(self):
        if self.refractory_input not in ("discard", "keep") or self.stim_to not in ("v", "g"):
            raise ValueError(f"unknown model variant: {self.refractory_input!r}, {self.stim_to!r}")

    @property
    def kick(self) -> float:
        return self.w_syn * self.f_poi


RUN1 = Params(refractory_input="keep", stim_to="g")   # the model of every run before amendment 6


def default_params() -> Params:
    """The published rules, or the earlier runs' with FLY_MODEL=run1 (read when a network is built)."""
    name = os.environ.get("FLY_MODEL", "published")
    if name not in ("published", "run1"):
        raise ValueError(f"FLY_MODEL is {name!r}; it is 'published' or 'run1'")
    return RUN1 if name == "run1" else Params()


def sort_edges(n: int, pre: np.ndarray, post: np.ndarray, weight: np.ndarray):
    """Edges grouped by presynaptic neuron: (post, weight, indptr)."""
    order = np.argsort(pre, kind="stable")
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(pre, minlength=n), out=indptr[1:])
    return (np.ascontiguousarray(post[order], dtype=np.int64),
            np.ascontiguousarray(weight[order], dtype=np.int32), indptr)


class Network:
    """N neurons; `pre`, `post`, `weight` are the edges (weight in signed synapse counts)."""

    def __init__(self, n: int, pre: np.ndarray, post: np.ndarray, weight: np.ndarray,
                 params: Params | None = None, presorted: bool = False):
        """With `presorted`, `pre` is the row-pointer array from `sort_edges`, saved to load fast."""
        self.n = int(n)
        params = self.p = params if params is not None else default_params()
        self._keep = params.refractory_input == "keep"
        if presorted:
            self._post, w, self._indptr = post, weight, pre
        else:
            self._post, w, self._indptr = sort_edges(self.n, pre, post, weight)
        self._w = w.astype(np.float32) * np.float32(params.w_syn)
        self._delay = max(1, round(params.t_dly / params.dt))
        self._rfc = np.full(self.n, max(1, round(params.t_rfc / params.dt)), dtype=np.int16)
        dt = params.dt
        self._eg = np.float32(np.exp(-dt / params.tau))
        self._ev = np.float32(np.exp(-dt / params.t_mbr))
        self._kg = np.float32(params.tau / (params.tau - params.t_mbr)
                              * (np.exp(-dt / params.tau) - np.exp(-dt / params.t_mbr)))
        self.reset()

    def reset(self) -> None:
        self.v = np.full(self.n, self.p.v_0, dtype=np.float32)
        self.g = np.zeros(self.n, dtype=np.float32)
        self._refr = np.zeros(self.n, dtype=np.int16)
        self._buf = np.zeros((self._delay, self.n), dtype=np.float32)
        self._t = 0

    def no_refractory(self, neurons: np.ndarray) -> None:
        """Input neurons have no refractory period (model.py sets rfc = 0 for Poisson targets)."""
        self._rfc[neurons] = 0

    def kick(self, neurons: np.ndarray, mv: float | None = None, to: str | None = None) -> None:
        """An input event on each listed neuron, on `to` or else on the parameters' `stim_to`.

        "v" is the published model's PoissonInput (target_var='v'): the event lands on the membrane and
        forces a spike at the next step. "g" (what the runs before amendment 6 used) adds it to the
        synaptic variable, so the spike follows 2 to 3 ms later and inhibition can veto it.
        """
        target = self.g if (to or self.p.stim_to) == "g" else self.v
        if not self._keep:          # published: v and g are read-only while a neuron is refractory
            neurons = np.asarray(neurons)
            neurons = neurons[self._refr[neurons] == 0]
        target[neurons] += np.float32(self.p.kick if mv is None else mv)

    def at_rest(self) -> bool:
        """True when nothing is in flight, every neuron is within 0.001 mV of rest and (published rules)
        none is refractory: `skip` does not run the refractory period down, so a network skipped while
        refractory would discard the next input. The runs before amendment 6 did not look at it."""
        if not self._keep and self._refr.any():
            return False
        return (not self._buf.any() and float(np.abs(self.g).max()) < 1e-4
                and float(np.abs(self.v - np.float32(self.p.v_0)).max()) < 1e-3)

    def skip(self, steps: int = 1) -> None:
        """Advance the clock without computing; only valid when `at_rest()`."""
        self._t += steps

    def step(self) -> np.ndarray:
        """Advance one step; return the indices of the neurons that spiked."""
        slot = self._t % self._delay
        arriving = self._buf[slot]
        active = self._refr == 0
        if self._keep:              # the runs before amendment 6: input lands on a refractory neuron too
            self.g += arriving
        else:                       # published: g is read-only to incoming synapses while refractory
            np.add(self.g, arriving, out=self.g, where=active)
        arriving[:] = 0.0
        v0 = np.float32(self.p.v_0)
        v_new = v0 + (self.v - v0) * self._ev + self.g * self._kg
        g_new = self.g * self._eg
        np.copyto(self.v, v_new, where=active)
        np.copyto(self.g, g_new, where=active)
        self._refr[~active] -= 1
        spiked = np.flatnonzero(self.v > self.p.v_th)
        if spiked.size:
            self.v[spiked] = self.p.v_rst
            self.g[spiked] = 0.0
            self._refr[spiked] = self._rfc[spiked]
            starts, ends = self._indptr[spiked], self._indptr[spiked + 1]
            lens = ends - starts
            total = int(lens.sum())
            if total:
                offs = np.repeat(starts - np.concatenate(([0], np.cumsum(lens)[:-1])), lens)
                edge = offs + np.arange(total)
                # the slot just cleared is read again `delay` steps from now
                arriving += np.bincount(self._post[edge], weights=self._w[edge],
                                        minlength=self.n).astype(np.float32)
        self._t += 1
        return spiked
