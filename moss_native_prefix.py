"""Reuse bit-identical CFG readouts while the native sampler runs every step."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import torch


def same_bits(a, b):
    return (a.shape == b.shape and a.dtype == b.dtype and
            torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def prefixes(phases, steps):
    routes = tuple(phases.get(i) for i in range(steps))
    return tuple(routes[:i + 1] for i in range(steps))


@dataclass(frozen=True)
class Readout:
    noisy: torch.Tensor
    denoised: torch.Tensor
    evals: tuple
    repeats: tuple

    def cost(self, depth):
        calls = [(depth * batch, length) for _, _, batch, length, _ in self.evals]
        calls += [(batch, length) for _, batch, length in self.repeats]
        return [sum(n * length**power for n, length in calls) for power in range(3)]


class PrefixMemo:
    """One case/seed/schedule only. A mismatch is evaluated normally, never reused."""

    def __init__(self, sigmas, seed, arms):
        self.sigmas = tuple(sigmas.tolist()[:-1])
        self.seed = seed
        self.shared = {key for key, count in Counter(key for phases in arms
                       for key in prefixes(phases, len(self.sigmas))).items() if count > 1}
        self.entries = {}

    def wrap(self, trace, phases):
        keys = prefixes(phases, len(self.sigmas))
        hits, misses = [], []
        saved_cost = [0, 0, 0]
        step = 0

        def predict(executor, x, timestep, model_options, seed):
            nonlocal step
            i = step
            step += 1
            if seed != self.seed or i >= len(keys) or timestep.numel() != 1 or abs(float(timestep) - self.sigmas[i]) > 1e-6:
                raise RuntimeError("unexpected native evaluation in the paired prefix cache")
            key = keys[i]
            if key not in self.shared:
                return executor(x, timestep, model_options, seed)
            entry = self.entries.get(key)
            noisy = x.detach().to(device="cpu", copy=True)
            if entry is not None and same_bits(noisy, entry.noisy):
                hits.append(i)
                trace.evals.extend(entry.evals)
                trace.repeats.extend(entry.repeats)
                for k, value in enumerate(entry.cost(trace.depth)):
                    saved_cost[k] += value
                return entry.denoised.to(device=x.device, copy=True)
            a, b = len(trace.evals), len(trace.repeats)
            value = executor(x, timestep, model_options, seed)
            if entry is None:
                self.entries[key] = Readout(noisy, value.detach().to(device="cpu", copy=True),
                                            tuple(trace.evals[a:]), tuple(trace.repeats[b:]))
            else:
                misses.append(i)
            return value

        def stats():
            if step != len(keys):
                raise RuntimeError("native sampler ended before all prefix checks were visited")
            return hits, misses, saved_cost

        return predict, stats
