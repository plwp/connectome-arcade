"""A leaky integrate-and-fire network whose connections can change with experience.

The neuron and synapse equations are those of `dives.fly_doom.lif` (Shiu et al. 2024), stepped in the
same order with the same 32-bit arithmetic, so a network with every extra switched off spikes exactly as
that engine does (tests/spiking/test_engine.py holds it to that). The loop is compiled with numba because
the learning arms play several thousand episodes.

Extras, each off unless asked for:

- spike-timing-dependent plasticity on a chosen set of excitatory connections. Each neuron keeps a
  trace of its recent spikes (decaying with `tau_pre`, `tau_post`). When the receiving neuron fires, each
  plastic connection into it gains `a_plus` x the sender's trace; when the sender fires, each plastic
  connection out of it loses `a_minus` x the receiver's trace.
    mode "stdp":  that change goes straight onto the weight.
    mode "rstdp": it goes onto the connection's eligibility trace, which decays with `tau_elig`, and
                  only `reward(r)` turns eligibility into a weight change (Izhikevich 2007). Eligibility
                  saturates at `elig_max`.
  Changes are in units of the connection's own ceiling and weights are clipped to [0, ceiling].
- short-term depression: each sender has a resource x in [0, 1]; a spike delivers weight x x and uses
  the fraction `std_u` of it; x recovers with `std_tau` (Tsodyks and Markram's depressing synapse).
- spike-frequency adaptation: each spike raises the neuron's threshold by `adapt_inc` mV, decaying with
  `adapt_tau`.
- background input: independent Poisson events of `noise_mv` on the synaptic variable.
- synaptic scaling (`normalise()`): the plastic connections into each neuron are rescaled so their sum
  returns to its starting value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from dives.fly_doom.lif import Params, default_params, sort_edges

MODES = {"off": 0, "stdp": 1, "rstdp": 2}


@dataclass(frozen=True)
class Plasticity:
    mode: str = "off"
    a_plus: float = 1.0
    a_minus: float = 1.0
    tau_pre: float = 20.0      # ms
    tau_post: float = 20.0     # ms
    tau_elig: float = 1000.0   # ms; Izhikevich 2007 uses one second
    rate: float = 0.01         # weight change per unit of (reward x eligibility), as a share of the ceiling
    elig_max: float = 1e9      # eligibility saturates here, so a busy connection is no more than fully eligible
    ceiling_factor: float = 2.0   # a connection's ceiling: this multiple of its starting weight ...
    ceiling_floor: float = 0.0    # ... or this many mV, whichever is larger
    exact_scaling: bool = False   # synaptic scaling hands a clipped connection's excess to the neuron's other inputs
    punish_spares_input: bool = False   # punishment skips connections that leave a stimulated neuron (brains.build)


@dataclass(frozen=True)
class Extras:
    std_u: float = 0.0         # 0 switches short-term depression off
    std_tau: float = 800.0     # ms
    adapt_inc: float = 0.0     # mV per spike; 0 switches adaptation off
    adapt_tau: float = 1000.0  # ms
    noise_hz: float = 0.0      # background events per neuron per second
    noise_mv: float = 0.0


@njit(cache=True)
def _seed(seed):
    np.random.seed(seed)


@njit(cache=True)
def _run(steps, t0, check_every, v, g, refr, rfc, buf, indptr, post, w, c,
         theta, th_inc, th_decay, xs, std_u, std_rec,
         mode, xpre, xpost, d_pre, d_post, a_plus, a_minus, rate, elig_max,
         p_out_ptr, p_out_pid, p_in_ptr, p_in_pid, p_pre, p_post, p_edge, elig, p_max,
         noise_lam, noise_mv, acc, touched, fired, out_idx, out_step, keep, seen, stat):
    """Advance up to `steps` steps. Returns (steps done, spikes written to out_idx/out_step)."""
    n = v.shape[0]
    delay = buf.shape[0]
    v0, v_rst, v_th, ev, eg, kg = c[0], c[1], c[2], c[3], c[4], c[5]
    n_out = 0
    done = 0
    for s in range(steps):
        t = t0 + s
        arriving = buf[t % delay]
        if noise_lam > 0.0:
            for _ in range(np.random.poisson(noise_lam)):
                j = np.random.randint(0, n)
                if keep or refr[j] == 0:
                    g[j] += noise_mv
        n_fired = 0
        for i in range(n):
            gi = g[i] + arriving[i]
            arriving[i] = np.float32(0.0)
            if refr[i] == 0:
                v[i] = (v0 + (v[i] - v0) * ev) + gi * kg
                g[i] = gi * eg
            else:
                if keep:               # the runs before amendment 6 kept input that arrived while refractory
                    g[i] = gi
                refr[i] -= 1
            if th_inc > 0.0:
                theta[i] *= th_decay
            if std_u > 0.0:
                xs[i] += (np.float32(1.0) - xs[i]) * std_rec
            if mode != 0:
                xpre[i] *= d_pre
                xpost[i] *= d_post
            if v[i] > v_th + theta[i]:
                fired[n_fired] = i
                n_fired += 1
        n_touched = 0
        old_pushes = 0
        for k in range(n_fired):
            i = fired[k]
            v[i] = v_rst
            g[i] = np.float32(0.0)
            refr[i] = rfc[i]
            if th_inc > 0.0:
                theta[i] += th_inc
            scale = 1.0
            if std_u > 0.0:
                scale = xs[i]
                xs[i] -= std_u * xs[i]
            for e in range(indptr[i], indptr[i + 1]):
                j = post[e]
                if acc[j] == 0.0:      # what the list did before amendment 7: counted, not acted on
                    old_pushes += 1
                if not seen[j]:        # its own mark: a sum of zero is not "not yet reached"
                    seen[j] = True
                    touched[n_touched] = j
                    n_touched += 1
                acc[j] += np.float64(w[e]) * scale
            if n_out < out_idx.shape[0]:
                out_idx[n_out] = i
                out_step[n_out] = t
                n_out += 1
        if old_pushes > stat[0]:
            stat[0] = old_pushes
        for k in range(n_touched):
            j = touched[k]
            arriving[j] += np.float32(acc[j])
            acc[j] = 0.0
            seen[j] = False
        if mode != 0 and n_fired > 0:
            # pairings use the traces as they stood before this step's spikes
            for k in range(n_fired):
                i = fired[k]
                for q in range(p_out_ptr[i], p_out_ptr[i + 1]):      # i fired as a sender: depress
                    p = p_out_pid[q]
                    d = -a_minus * xpost[p_post[p]]
                    if mode == 2:
                        elig[p] += d
                    else:
                        e = p_edge[p]
                        w[e] = min(max(w[e] + rate * d * p_max[p], np.float32(0.0)), p_max[p])
                for q in range(p_in_ptr[i], p_in_ptr[i + 1]):        # i fired as a receiver: potentiate
                    p = p_in_pid[q]
                    d = a_plus * xpre[p_pre[p]]
                    if mode == 2:
                        elig[p] = min(elig[p] + d, elig_max)
                    else:
                        e = p_edge[p]
                        w[e] = min(max(w[e] + rate * d * p_max[p], np.float32(0.0)), p_max[p])
            for k in range(n_fired):
                i = fired[k]
                xpre[i] += np.float32(1.0)
                xpost[i] += np.float32(1.0)
        done = s + 1
        if check_every > 0 and n_fired == 0 and t % check_every == 0:
            break
    return done, n_out


class Network:
    """`indptr`, `post`, `weight_mv` are the connections grouped by sender (see `from_edges`).

    `plastic` is a boolean mask over the connections, in the same order.
    """

    def __init__(self, n: int, indptr: np.ndarray, post: np.ndarray, weight_mv: np.ndarray,
                 params: Params | None = None, plasticity: Plasticity = Plasticity(), extras: Extras = Extras(),
                 plastic: np.ndarray | None = None, seed: int = 0):
        params = params if params is not None else default_params()
        self.n, self.p, self.plasticity, self.extras = int(n), params, plasticity, extras
        self._keep = params.refractory_input == "keep"
        self._indptr = np.ascontiguousarray(indptr, dtype=np.int64)
        self._post = np.ascontiguousarray(post, dtype=np.int64)
        self.w = np.ascontiguousarray(weight_mv, dtype=np.float32).copy()
        dt = params.dt
        self._delay = max(1, round(params.t_dly / dt))
        self._rfc = np.full(self.n, max(1, round(params.t_rfc / dt)), dtype=np.int16)
        f = np.float32
        self._c = np.array([params.v_0, params.v_rst, params.v_th, np.exp(-dt / params.t_mbr),
                            np.exp(-dt / params.tau),
                            params.tau / (params.tau - params.t_mbr)
                            * (np.exp(-dt / params.tau) - np.exp(-dt / params.t_mbr))], dtype=np.float32)
        pl, ex = plasticity, extras
        self._mode = MODES[pl.mode]
        self._d_pre, self._d_post = f(np.exp(-dt / pl.tau_pre)), f(np.exp(-dt / pl.tau_post))
        self._elig_step = float(np.exp(-dt / pl.tau_elig))
        self._th_decay = f(np.exp(-dt / ex.adapt_tau))
        self._std_rec = f(1.0 - np.exp(-dt / ex.std_tau))
        self._noise_lam = float(self.n * ex.noise_hz * dt / 1000.0)
        # the plastic connections, indexed three ways
        pid = np.flatnonzero(plastic) if plastic is not None else np.zeros(0, dtype=np.int64)
        if pid.size and (self.w[pid] < 0).any():
            raise ValueError("only excitatory connections can be plastic")
        pre_of_edge = np.repeat(np.arange(self.n), np.diff(self._indptr))
        self.p_edge = pid.astype(np.int64)
        self.p_pre = pre_of_edge[pid].astype(np.int64)
        self.p_post = self._post[pid].astype(np.int64)
        self.w0 = self.w[pid].copy()
        self.p_max = np.maximum(self.w0 * f(pl.ceiling_factor), f(pl.ceiling_floor)).astype(np.float32)
        self.elig = np.zeros(pid.size, dtype=np.float32)
        self.p_spared = np.zeros(pid.size, dtype=bool)      # plastic connections punishment does not touch
        self._p_out_ptr, self._p_out_pid = _group(self.n, self.p_pre)
        self._p_in_ptr, self._p_in_pid = _group(self.n, self.p_post)
        self._in_sum0 = np.bincount(self.p_post, weights=self.w0, minlength=self.n)
        self._acc = np.zeros(self.n, dtype=np.float64)
        self._touched = np.zeros(self.n, dtype=np.int64)
        self._seen = np.zeros(self.n, dtype=np.bool_)
        self._stat = np.zeros(1, dtype=np.int64)
        self._fired = np.zeros(self.n, dtype=np.int64)
        self._out_idx = np.zeros(max(4096, 64 * self.n), dtype=np.int64)
        self._out_step = np.zeros_like(self._out_idx)
        _seed(int(seed))
        self.reset()

    @classmethod
    def from_edges(cls, n: int, pre, post, weight_mv, plastic=None, **kw) -> "Network":
        pre, post = np.asarray(pre, dtype=np.int64), np.asarray(post, dtype=np.int64)
        order = np.argsort(pre, kind="stable")
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.bincount(pre, minlength=n), out=indptr[1:])
        mask = None if plastic is None else np.asarray(plastic, dtype=bool)[order]
        return cls(n, indptr, post[order], np.asarray(weight_mv, dtype=np.float32)[order], plastic=mask, **kw)

    def reset(self) -> None:
        self.v = np.full(self.n, self.p.v_0, dtype=np.float32)
        self.g = np.zeros(self.n, dtype=np.float32)
        self._refr = np.zeros(self.n, dtype=np.int16)
        self._buf = np.zeros((self._delay, self.n), dtype=np.float32)
        self.theta = np.zeros(self.n, dtype=np.float32)
        self.xs = np.ones(self.n, dtype=np.float32)
        self.xpre = np.zeros(self.n, dtype=np.float32)
        self.xpost = np.zeros(self.n, dtype=np.float32)
        self.elig[:] = 0.0
        self.t = 0

    def no_refractory(self, neurons: np.ndarray) -> None:
        self._rfc[neurons] = 0

    def kick(self, neurons: np.ndarray, mv: float | None = None, to: str | None = None) -> None:
        target = self.g if (to or self.p.stim_to) == "g" else self.v
        if not self._keep:
            neurons = np.asarray(neurons)
            neurons = neurons[self._refr[neurons] == 0]
        target[neurons] += np.float32(self.p.kick if mv is None else mv)

    @property
    def max_old_list_pushes(self) -> int:
        """The most entries the per-step list of before amendment 7 would have been asked to hold in one
        step of this network's life (it had room for `n`). A diagnostic; it changes nothing."""
        return int(self._stat[0])

    def at_rest(self) -> bool:
        if not self._keep and self._refr.any():     # see lif.Network.at_rest
            return False
        return (not self._buf.any() and float(np.abs(self.g).max()) < 1e-4
                and float(np.abs(self.v - np.float32(self.p.v_0)).max()) < 1e-3)

    def skip(self, steps: int = 1) -> None:
        """Advance the clock without computing; only valid when `at_rest()`. Slow traces still decay."""
        self.t += steps
        if self._mode:
            self.xpre *= self._d_pre ** steps
            self.xpost *= self._d_post ** steps
            self.elig *= np.float32(self._elig_step ** steps)

    def run(self, steps: int, check_every: int = 0) -> tuple[int, np.ndarray, np.ndarray]:
        """Advance up to `steps` steps; returns (steps done, neuron of each spike, step of each spike).

        With `check_every`, returns early after a step with no spike whose index divides by it, so the
        caller can test `at_rest()` at the moments `dives.fly_doom.flysource` does.
        """
        pl, ex = self.plasticity, self.extras
        f = np.float32
        done, n_out = _run(
            int(steps), int(self.t), int(check_every), self.v, self.g, self._refr, self._rfc, self._buf,
            self._indptr, self._post, self.w, self._c,
            self.theta, f(ex.adapt_inc), self._th_decay, self.xs, f(ex.std_u), self._std_rec,
            self._mode, self.xpre, self.xpost, self._d_pre, self._d_post, f(pl.a_plus), f(pl.a_minus), f(pl.rate),
            f(pl.elig_max),
            self._p_out_ptr, self._p_out_pid, self._p_in_ptr, self._p_in_pid, self.p_pre, self.p_post,
            self.p_edge, self.elig, self.p_max, self._noise_lam, f(ex.noise_mv),
            self._acc, self._touched, self._fired, self._out_idx, self._out_step, self._keep, self._seen, self._stat)
        self.t += done
        if self._mode == 2 and self.elig.size:
            self.elig *= np.float32(self._elig_step ** done)
        return done, self._out_idx[:n_out].copy(), self._out_step[:n_out].copy()

    def step(self) -> np.ndarray:
        return self.run(1)[1]

    # learning -------------------------------------------------------------------------------------

    def reward(self, r: float) -> None:
        """Turn eligibility into weight change: +r strengthens what was recently causal, -r weakens it."""
        if self._mode != 2 or not self.elig.size:
            return
        change = np.float32(self.plasticity.rate * r) * self.elig * self.p_max
        if r < 0:
            change[self.p_spared] = 0.0
        self.w[self.p_edge] = np.clip(self.w[self.p_edge] + change, 0.0, self.p_max)

    def spare(self, neurons: np.ndarray) -> None:
        """Punishment (negative reward) no longer touches plastic connections that leave these neurons.
        The second Doom run's punishment fell on whatever had just fired, which is the pathway carrying the
        warning; reward still reaches them."""
        self.p_spared = np.isin(self.p_pre, neurons)

    def normalise(self) -> None:
        """Synaptic scaling: plastic input to each neuron is rescaled towards its starting total.

        Each connection is then clipped at its ceiling and the clipped part is not handed to the neuron's
        other inputs, so a total can fall short; a neuron whose plastic inputs are all zero stays at zero
        (README amendment 5, item 5). Left as it ran in the registered learning run.

        With `exact_scaling` (the Pong dive) the clipped part is handed on: the inputs still under their
        ceilings are scaled again until the total is back, or every input is at its ceiling."""
        if not self.p_edge.size:
            return
        if self.plasticity.exact_scaling:
            w = self.w[self.p_edge].astype(np.float64)
            pmax = self.p_max.astype(np.float64)
            free = np.ones(w.size, dtype=bool)                 # not yet pinned at its ceiling
            for _ in range(20):
                fixed = np.bincount(self.p_post, weights=np.where(free, 0.0, w), minlength=self.n)
                loose = np.bincount(self.p_post, weights=np.where(free, w, 0.0), minlength=self.n)
                scale = np.divide(self._in_sum0 - fixed, loose, out=np.ones(self.n), where=loose > 0)
                w = np.where(free, w * np.maximum(scale, 0.0)[self.p_post], w)
                over = free & (w >= pmax)
                w = np.minimum(w, pmax)
                if not over.any():
                    break
                free &= ~over
            self.w[self.p_edge] = w.astype(np.float32)
            return
        now = np.bincount(self.p_post, weights=self.w[self.p_edge], minlength=self.n)
        scale = np.divide(self._in_sum0, now, out=np.ones(self.n), where=now > 0)
        self.w[self.p_edge] = np.minimum(self.w[self.p_edge] * scale[self.p_post].astype(np.float32), self.p_max)

    def plastic_weights(self) -> np.ndarray:
        return self.w[self.p_edge].copy()

    def set_plastic_weights(self, w: np.ndarray) -> None:
        if w.shape != self.p_edge.shape:
            raise ValueError(f"expected {self.p_edge.shape[0]} plastic weights, got {w.shape[0]}")
        self.w[self.p_edge] = w.astype(np.float32)


def _group(n: int, key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row pointers and member ids for the plastic connections grouped by `key` (a neuron index each)."""
    ptr = np.zeros(n + 1, dtype=np.int64)
    if key.size:
        np.cumsum(np.bincount(key, minlength=n), out=ptr[1:])
    return ptr, np.argsort(key, kind="stable").astype(np.int64)


__all__ = ["Extras", "Network", "Params", "Plasticity", "sort_edges"]
