"""Measure and compare native layout corrections in hidden-state RMS units."""

from math import isfinite, sqrt
from struct import pack, unpack

import torch

from moss_scale_loop import image_tokens


MODES = ("mean_only", "spatial_only", "aligned")


def rms(value):
    return torch.linalg.vector_norm(value.flatten(1), dim=1) / sqrt(value[0].numel())


def branch_keys(index, options, batch):
    branches = options.get("cond_or_uncond", ())
    if len(branches) != batch or len(set(branches)) != batch or any(b not in (0, 1) for b in branches):
        raise RuntimeError("expected one row per native CFG branch")
    return [(index, b) for b in branches]


def apply_gain(image, delta, gain):
    return (image.float() + gain * image_tokens(delta)).to(image.dtype)


class StrengthProbe:
    """Profile all three fixed-gain writes at the same input without changing the stream."""

    def __init__(self):
        self.points = {}

    def __call__(self, delta, image, index, options, strength):
        keys = branch_keys(index, options, len(image))
        mean = delta.mean(dim=(-2, -1), keepdim=True)
        parts = (mean, delta - mean, delta)
        quantities = []
        for part in parts:
            change = apply_gain(image, part, strength).float().sub_(image.float())
            quantities.extend((rms(part) * strength, rms(change), (change != 0).float().mean(dim=(1, 2))))
        for point, values in zip(keys, torch.stack(quantities, dim=1).cpu().tolist(), strict=True):
            if point in self.points or not all(isfinite(v) for v in values):
                raise RuntimeError("duplicate or nonfinite native dose observation")
            i, branch = point
            self.points[point] = {"index": i, "cfg_branch": branch, "native_dtype": str(image.dtype),
                                  **{mode: dict(zip(("intended_rms", "applied_rms", "changed_fraction"),
                                                    values[j * 3:j * 3 + 3], strict=True))
                                     for j, mode in enumerate(MODES)}}
        return None

    def report(self, phases):
        expected = {(i, branch) for i in phases for branch in (0, 1)}
        if set(self.points) != expected:
            raise RuntimeError("native dose observations did not cover all replay steps and CFG branches")
        return [self.points[key] for key in sorted(self.points)]


HEADROOM = 0.8
RELATIVE_TOLERANCE = 0.01


def match_gain(image, part, target, ceiling):
    """Find a bounded gain using the actual cast-back update, not its FP32 proxy."""
    base = image.float()
    tokens = image_tokens(part)
    raw = float(rms(part)[0])
    if not isfinite(raw) or not (isfinite(target) and target > 0 and 0 < ceiling <= 0.5):
        raise RuntimeError("invalid native RMS target, proposal, or gain ceiling")

    def measure(gain):
        updated = (base + gain * tokens).to(image.dtype)
        amount = float(rms(updated.float() - base)[0])
        if not isfinite(amount):
            raise RuntimeError("nonfinite cast-back update")
        return updated, amount, gain

    tolerance = RELATIVE_TOLERANCE * target
    gain = min(ceiling, target / raw) if raw else ceiling
    best = measure(gain)
    if abs(best[1] - target) <= tolerance or (gain == ceiling and best[1] < target):
        return best
    low, high = (0., gain) if best[1] > target else (gain, ceiling)
    if best[1] < target and gain < ceiling:
        capped = measure(ceiling)
        if capped[1] <= target + tolerance:
            return capped
        if abs(capped[1] - target) < abs(best[1] - target):
            best = capped
    for _ in range(14):
        next_gain = (low + high) / 2
        trial = measure(next_gain)
        if abs(trial[1] - target) < abs(best[1] - target):
            best = trial
        if abs(best[1] - target) <= tolerance:
            break
        if trial[1] > target:
            high = next_gain
        else:
            low = next_gain
    return best


def cast_back_bracket(image, part, target, ceiling):
    """Bracket a target on the float32 gain lattice at one fixed native state."""
    base, tokens = image.float(), image_tokens(part)
    high, = unpack(">I", pack(">f", ceiling))

    def measure(bits):
        gain, = unpack(">f", pack(">I", bits))
        change = (base + gain * tokens).to(image.dtype).float().sub_(base)
        amount = float(rms(change)[0])
        if not isfinite(amount):
            raise RuntimeError("nonfinite cast-back bracket")
        return {"gain": min(ceiling, gain), "applied_rms": amount}

    low = 0
    below, above = measure(low), measure(high)
    if above["applied_rms"] < target:
        return {"below": above, "above": None}
    while high - low > 1:
        middle = (low + high) // 2
        point = measure(middle)
        if point["applied_rms"] < target:
            low, below = middle, point
        else:
            high, above = middle, point
    return {"below": below, "above": above}


class MatchedStrengthWriter:
    """Find a nominal mean write or match that write's achieved native RMS."""

    def __init__(self, probe, mode, *, anchor=None):
        if mode not in MODES:
            raise ValueError("unknown strength-matched mode")
        if anchor is not None and (mode == "mean_only" or anchor.mode != "mean_only" or anchor.probe is not probe):
            raise ValueError("use the mean writer of the same case as the strength anchor")
        self.probe, self.mode, self.anchor = probe, mode, anchor
        self.points = {}

    def __call__(self, delta, image, index, options, strength):
        keys = branch_keys(index, options, len(image))
        if self.mode == "aligned":
            part = delta
        else:
            mean = delta.mean(dim=(-2, -1), keepdim=True)
            part = mean if self.mode == "mean_only" else delta - mean
        updates = []
        for row, key in enumerate(keys):
            if key in self.points or key not in self.probe.points:
                raise RuntimeError("missing or duplicate common reference dose")
            nominal = HEADROOM * min(self.probe.points[key][mode]["applied_rms"] for mode in MODES)
            base = image[row:row + 1]
            diagnostics = {}
            if self.anchor is None:
                target = nominal
            else:
                if key not in self.anchor.points:
                    raise RuntimeError("missing mean-route anchor dose")
                anchor = self.anchor.points[key]
                target = anchor["applied_rms"]
                if (self.mode == "spatial_only" and index == min(i for i, _ in self.probe.points)
                        and anchor["relative_error"] > RELATIVE_TOLERANCE):
                    proposal = mean[row:row + 1]
                    renorm = float(rms(apply_gain(base, proposal, anchor["gain"]).float() - base.float())[0])
                    diagnostics["nominal_mean_bracket"] = {"replayed_anchor_rms": renorm,
                                                          **cast_back_bracket(base, proposal, nominal, strength)}
            output, achieved, gain = match_gain(base, part[row:row + 1], target, strength)
            self.points[key] = {"index": index, "cfg_branch": key[1], "target_rms": target,
                                "applied_rms": achieved, "gain": gain,
                                "relative_error": abs(achieved / target - 1), **diagnostics}
            updates.append(output)
        return updates[0] if len(updates) == 1 else torch.cat(updates, dim=0)

    def report(self, phases):
        self.probe.report(phases)
        if set(self.points) != set(self.probe.points):
            raise RuntimeError("incomplete strength-matching trace")
        return [self.points[key] for key in sorted(self.points)]
