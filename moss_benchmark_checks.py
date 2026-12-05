"""Checks for the wide native replay protocol; no sampler or model loading."""

from math import isfinite

from moss_native_strength import HEADROOM as COMPONENT_HEADROOM, MODES, RELATIVE_TOLERANCE


SIZE = (1536, 864)
STEPS = 26
GROUP_WIDTH = 6
GAIN = 0.2
KEYS = ("block_condition_passes", "tokens", "attention_pairs")
REFERENCE, UNIFORM, FIXED, ADAPTIVE = "native_readonly", "foveated_uniform", "foveated_fixed", "foveated_adaptive"
TOPOLOGY = {REFERENCE: "adaptive_mixed", UNIFORM: "uniform", FIXED: "fixed_mixed", ADAPTIVE: "adaptive_mixed"}
HEADROOM = 0.60
WRITES = {"native_reference": "read_only", "strength_mean": "mean_only",
          "strength_spatial": "spatial_only", "strength_full": "aligned"}


def point_key(point):
    return point["index"], point["cfg_branch"]


def check_work(stats, lengths, *, steps, layout_steps, prefix=""):
    w, h = SIZE
    spatial = (w // 16) * (h // 16)
    full = [spatial + n for n in lengths]
    pooled = [spatial // 4 + n for n in lengths]
    for power, key in enumerate(KEYS):
        expected = 42 * steps * sum(n**power for n in full) + GROUP_WIDTH * layout_steps * sum(n**power for n in pooled)
        if stats[prefix + key] != expected:
            raise RuntimeError(f"unexpected native {prefix}{key}: {stats[prefix + key]} != {expected}")


def dose_error(rows, phases):
    expected = [(i, branch) for i in sorted(phases) for branch in (0, 1)]
    if any(list(map(point_key, row)) != expected for row in rows.values()):
        raise RuntimeError("dose traces do not cover the same step and CFG branches")
    worst = 0.
    for ref, *points in zip(*(rows[name] for name in TOPOLOGY), strict=True):
        target = HEADROOM * ref["fixed_gain_rms"]
        if not isfinite(target) or target <= 0 or any(
                p["target_rms"] != target or not 0 < p["gain"] <= GAIN for p in points):
            raise RuntimeError("dose traces used a different reference or gain ceiling")
        applied = [p["applied_rms"] for p in points]
        if any(not isfinite(x) or x <= 0 for x in applied):
            raise RuntimeError("nonpositive or nonfinite matched BF16 write")
        worst = max(worst, max(applied) / min(applied) - 1, *(abs(x / target - 1) for x in applied))
    return worst


def validate_strength_case(case, phases):
    arms = case["arms"]
    reference = arms["native_reference"]["writeback_strength"]
    mean = arms["strength_mean"]["writeback_strength"]
    expected_keys = [(i, branch) for i in sorted(phases) for branch in (0, 1)]
    maximum = 0.0
    for name in WRITES:
        arm = arms[name]
        if arm["executed_block_condition_passes"] != 2220 or arm["denoiser_evals"] != STEPS:
            raise RuntimeError("unexpected physical work in the writeback-strength comparison")
        if arm["reused_block_condition_passes"] or arm["sampling_wait_seconds"]:
            raise RuntimeError("unexpected prefix reuse or pacing in the strength comparison")
        if list(map(point_key, arm["writeback_strength"])) != expected_keys:
            raise RuntimeError("incomplete or misordered step/CFG strength records")
        if name == "native_reference":
            continue
        for before, anchor, after in zip(reference, mean, arm["writeback_strength"], strict=True):
            weakest = min(before[mode]["applied_rms"] for mode in MODES)
            if name == "strength_mean":
                expected = COMPONENT_HEADROOM * weakest
                if not 0 < after["applied_rms"] <= weakest:
                    raise RuntimeError("mean anchor must be positive and no stronger than the weakest fixed-gain probe")
            else:
                expected = anchor["applied_rms"]
            if after["target_rms"] != expected or not isfinite(expected) or expected <= 0:
                raise RuntimeError("a route did not use the prescribed branch target")
            if not 0 <= after["gain"] <= GAIN:
                raise RuntimeError("matched gain exceeded the fixed-gain ceiling")
            if name == "strength_mean":
                continue  # Its realized RMS, not the nominal probe target, defines the match.
            error = abs(after["applied_rms"] / expected - 1)
            if not error <= RELATIVE_TOLERANCE:
                raise RuntimeError(f"{name} missed its RMS target at eval {after['index']}, CFG {after['cfg_branch']}: "
                                   f"wanted {expected:.6g}, wrote {after['applied_rms']:.6g} at gain {after['gain']:.6g}")
            maximum = max(maximum, error)
    return maximum
