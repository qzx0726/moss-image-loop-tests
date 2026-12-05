"""Matched-budget, fixed-t MOSS-Image block-reuse inference probes.

The T arms repeat individual pretrained blocks (zero-shot, not the trained
contiguous-group adapter). Compare scheduler changes on the unmodified model.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class Arm:
    name: str
    steps: int
    phase: str | None = None
    late_dense: bool = False


def plan_arms(steps: int, layers: int, loop_layers: int) -> tuple[Arm, ...]:
    if steps < 4 or steps % 2 or not 0 < loop_layers < layers:
        raise ValueError("use even steps >= 4 and a loop layer count between 1 and depth - 1")
    extra, remainder = divmod(steps // 2 * loop_layers, layers)
    if not extra or remainder:
        raise ValueError("half of steps times loop_layers must be a positive multiple of the DiT depth")
    return (Arm("baseline", steps), Arm("T_high", steps, "high"), Arm("T_low", steps, "low"),
            Arm("D_more", steps + extra), Arm("D_late", steps, late_dense=True))


def validate_schedule(sigmas: torch.Tensor, steps: int) -> torch.Tensor:
    sigmas = sigmas.detach().float().cpu()
    if (sigmas.shape != (steps + 1,) or not torch.isfinite(sigmas).all()
            or sigmas[-1].item() != 0 or not bool((sigmas[1:] < sigmas[:-1]).all())):
        raise ValueError("Euler probe requires a finite strictly decreasing schedule ending at zero")
    return sigmas


def late_dense_schedule(full_schedule: torch.Tensor, steps: int, power: float = 1.65) -> torch.Tensor:
    """Select more low-noise points without changing solver, endpoints, or call count."""
    available = len(full_schedule) - 1
    full = validate_schedule(full_schedule, available)
    if not 2 <= steps <= available or power <= 1:
        raise ValueError("need a larger reference grid and a power greater than one")
    remaining = torch.linspace(1.0, 0.0, steps, dtype=torch.float64).pow(power)
    proposed = ((available - 1) * (1 - remaining)).round().long().tolist()
    indices = []
    for i, index in enumerate(proposed):
        start = 0 if not indices else indices[-1] + 1
        end = available - steps + i
        indices.append(max(start, min(index, end)))
    return validate_schedule(torch.cat((full[indices], full[-1:])), steps)


@dataclass
class ProbeTrace:
    layer_count: int
    evals: list[tuple[float, int, bool]] = field(default_factory=list)
    extra_calls: int = 0
    extra_examples: int = 0

    def as_dict(self) -> dict:
        return {
            "sigma_trace": [dict(sigma=t, condition_batch=b, loop_active=active) for t, b, active in self.evals],
            "denoiser_batches": len(self.evals),
            "denoiser_evals": len({round(t, 7) for t, _, _ in self.evals}),
            "condition_passes": sum(b for _, b, _ in self.evals),
            "extra_block_batches": self.extra_calls,
            "extra_block_condition_passes": self.extra_examples,
            "block_batches": self.layer_count * len(self.evals) + self.extra_calls,
            "block_condition_passes": self.layer_count * sum(b for _, b, _ in self.evals) + self.extra_examples,
        }


def attach_probes(patcher, arm: Arm, sigmas: torch.Tensor, *, loop_layers: int,
                  strength: float = 0.25, pause_allocator=nullcontext):
    """Clone the patcher; do not change its checkpoint or its original patch table."""
    model = patcher.get_model_object("diffusion_model")
    layers = len(model.layers)
    if not 0 < loop_layers < layers or not 0.0 < strength <= 1.0:
        raise ValueError("invalid loop layer count or strength")
    schedule = validate_schedule(sigmas, arm.steps)
    if arm.phase not in (None, "high", "low"):
        raise ValueError("unexpected loop phase")
    middle = arm.steps // 2
    cutoff = float((schedule[middle - 1] + schedule[middle]) * 0.5)
    start = (layers - loop_layers) // 2
    if arm.phase and start == 0:
        raise ValueError("the loop window must exclude the layer-zero measurement hook")
    trace = ProbeTrace(layers)
    patched = patcher.clone()
    # Each native forward copies transformer_options, and dispatches these hooks in layer order.
    key = "_moss_real_ab_loop_active"

    def measure(args, extra):
        options = args["transformer_options"]
        x = args["img"]
        t = options.get("sigmas")
        if t is None:
            raise RuntimeError("MOSS forward did not expose the current sampler sigma")
        first = float(t.reshape(-1)[0])
        active = ((arm.phase == "high" and first >= cutoff) or
                  (arm.phase == "low" and first < cutoff))
        options[key] = active
        trace.evals.append((first, x.shape[0], active))
        return extra["original_block"](args)

    def rerun(args, extra):
        original = extra["original_block"]
        hidden = original(args)["img"]
        if args["transformer_options"][key]:
            with pause_allocator():
                proposal = original({**args, "img": hidden.clone()})["img"]
            hidden = torch.lerp(hidden, proposal, strength)
            trace.extra_calls += 1
            trace.extra_examples += hidden.shape[0]
        return {"img": hidden}

    patched.set_model_patch_replace(measure, "dit", "single_block", 0)
    if arm.phase:
        for index in range(start, start + loop_layers):
            patched.set_model_patch_replace(rerun, "dit", "single_block", index)
    return patched, trace


def check_trace(arm: Arm, trace: ProbeTrace, schedule: torch.Tensor, loop_layers: int) -> dict:
    """Reject misleading budgets if a solver, allocator, or hook behaves differently."""
    report = trace.as_dict()
    expected_sigmas = validate_schedule(schedule, arm.steps)[:-1]
    seen = torch.tensor(list(dict.fromkeys(t for t, _, _ in trace.evals)))
    if seen.shape != expected_sigmas.shape or not torch.allclose(seen, expected_sigmas, rtol=1e-5, atol=1e-6):
        raise RuntimeError(f"{arm.name}: observed denoiser sigmas differ from the Euler schedule")
    active_sigmas = {t for t, _, active in trace.evals if active}
    if len(active_sigmas) != (arm.steps // 2 if arm.phase else 0):
        raise RuntimeError(f"{arm.name}: observed {len(active_sigmas)} active sigma values")
    if trace.extra_examples != loop_layers * sum(b for _, b, active in trace.evals if active):
        raise RuntimeError(f"{arm.name}: observed extra block calls do not match the intended phase")
    return report


def verify_budgets(reports: dict[str, dict]) -> dict:
    costs = {name: report["block_condition_passes"] for name, report in reports.items()}
    return {
        "cost_by_arm": costs,
        "T_high_T_low_D_more_matched": (len({costs[x] for x in ("T_high", "T_low", "D_more")}) == 1
                                        if {"T_high", "T_low", "D_more"} <= costs.keys() else None),
        "baseline_D_late_matched": (costs["baseline"] == costs["D_late"]
                                    if {"baseline", "D_late"} <= costs.keys() else None),
        "cost_definition": "executed MOSS transformer blocks summed over conditional and unconditional examples, not FLOPs or elapsed time",
    }
