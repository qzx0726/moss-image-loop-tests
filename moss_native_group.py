"""Dual-scale contiguous recurrence on Comfy's frozen native INT8 MOSS T2I blocks."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from time import perf_counter

import torch
import torch.nn.functional as F

from moss_native_foveated import TOPOLOGIES, pack_mixed, validate_mixed_grid
from moss_real_ab_eval import validate_schedule
from moss_scale_loop import detail_band, image_grid, image_tokens, pooled_centers


_PHASE = "_moss_native_group_phase"


def replay_phases(sigmas, layout=3, detail=4):
    schedule = validate_schedule(sigmas, len(sigmas) - 1).tolist()[:-1]

    def choose(indices, n):
        if not 0 <= n <= len(indices):
            raise ValueError("schedule does not have enough evaluations in the replay band")
        if n == 0:
            return []
        if n == 1:
            return [indices[len(indices) // 2]]
        return [indices[round(j * (len(indices) - 1) / (n - 1))] for j in range(n)]

    coarse = choose([i for i, sigma in enumerate(schedule) if 5 / 6 <= sigma < 1], layout)
    fine = choose([i for i, sigma in enumerate(schedule) if 0 < sigma <= 0.65], detail)
    return {**dict.fromkeys(coarse, "layout"), **dict.fromkeys(fine, "detail")}


@dataclass
class LayoutProfile:
    timings: list = field(default_factory=list)
    allocations: list = field(default_factory=list)

    @contextmanager
    def time(self, stage, image):
        if image.is_cuda:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            yield
            end.record()
        else:
            start = perf_counter()
            yield
            end = perf_counter()
        self.timings.append((stage, start, end))

    def report(self):
        totals = {"pack_ms": 0., "expand_ms": 0.}
        for stage, start, end in self.timings:
            totals[stage] += (end - start) * 1000 if isinstance(start, float) else start.elapsed_time(end)
        allocations = [{"index": index, "cfg_branch": branch, "split_cells": s, "merged_anchors": m}
                       for index, branches, split, merged in self.allocations
                       for branch, s, m in zip(branches, split.tolist(), merged.tolist(), strict=True)]
        return {**totals, "allocations": allocations}


@dataclass
class NativeGroupTrace:
    depth: int
    evals: list[tuple[int, float, int, int, str | None]] = field(default_factory=list)
    repeats: list[tuple[str, int, int]] = field(default_factory=list)
    layout: LayoutProfile | None = None

    def time_layout(self, stage, image):
        return nullcontext() if self.layout is None else self.layout.time(stage, image)

    def report(self, steps, phases, group_width, *, conditions=2):
        if list(dict.fromkeys(i for i, *_ in self.evals)) != list(range(steps)):
            raise RuntimeError("observed sampler evaluations do not match the intended schedule")
        counts = [0] * steps
        replay_expected = []
        tokens = attention_pairs = 0
        for i, sigma, batch, length, phase in self.evals:
            counts[i] += batch
            tokens += self.depth * batch * length
            attention_pairs += self.depth * batch * length**2
            if phase != phases.get(i):
                raise RuntimeError("wrong replay route at the observed sigma")
            if phase is not None:
                replay_expected += [(phase, batch)] * group_width
        if counts != [conditions] * steps:
            raise RuntimeError("condition batching changed the comparison budget")
        if [(phase, batch) for phase, batch, length in self.repeats] != replay_expected:
            raise RuntimeError("observed extra group calls differ from the intended budget")
        extra = sum(batch for _, batch, _ in self.repeats)
        return {"denoiser_evals": steps, "denoiser_batches": len(self.evals),
                "block_condition_passes": self.depth * sum(counts) + extra,
                "replay_block_condition_passes": extra,
                "layout_block_condition_passes": sum(b for phase, b, _ in self.repeats if phase == "layout"),
                "detail_block_condition_passes": sum(b for phase, b, _ in self.repeats if phase == "detail"),
                "tokens": tokens + sum(b * n for _, b, n in self.repeats),
                "attention_pairs": attention_pairs + sum(b * n**2 for _, b, n in self.repeats),
                "sampler_trace": [{"index": i, "sigma": s, "batch": b, "tokens": n, "phase": p}
                                  for i, s, b, n, p in self.evals]}


def attach_group_loop(patcher, sigmas, *, hw, text_lengths, phases, start=18, width=6,
                      strength=0.2, pause_allocator=nullcontext, layout_writeback="aligned", layout_writer=None,
                      layout_read="post", layout_topology="uniform", profile_layout=False):
    """Patch only a clone. Intended for native T2I without references or attention bias."""
    if layout_read not in ("post", "mixed_depth"):
        raise ValueError("unknown native layout read")
    if layout_topology not in TOPOLOGIES:
        raise ValueError("unknown native layout topology")
    if layout_topology != "uniform":
        validate_mixed_grid(*hw)
        if layout_read != "post" or layout_writeback != "aligned":
            raise ValueError("mixed topology uses only the post-group read and aligned writeback")
    if layout_writeback not in ("aligned", "mirror_x", "mean_only", "spatial_only"):
        raise ValueError("unknown layout writeback")
    if layout_writer is not None and layout_writeback != "aligned":
        raise ValueError("choose either a custom layout writer or a preset writeback")
    schedule = validate_schedule(sigmas, len(sigmas) - 1).tolist()[:-1]
    h, w = hw
    spatial = h * w
    model = patcher.get_model_object("diffusion_model")
    depth = len(model.layers)
    if min(hw) < 2 or h % 2 or w % 2 or not 1 <= start < start + width <= depth or not 0 < strength <= 0.5:
        raise ValueError("expected even image grid, internal contiguous group, and bounded strength")
    if any(not 0 <= i < len(schedule) or phase not in ("layout", "detail") for i, phase in phases.items()):
        raise ValueError("invalid recurrence schedule")
    text_lengths = frozenset(text_lengths)
    if not text_lengths or min(text_lengths) < 1:
        raise ValueError("need the actual native text lengths to guard T2I token slicing")
    phases = dict(phases)
    trace = NativeGroupTrace(depth, layout=LayoutProfile() if profile_layout else None)
    patched = patcher.clone()

    def measure(args, extra):
        opts = args["transformer_options"]
        x = args["img"]
        current = opts.get("sigmas")
        if current is None:
            raise RuntimeError("native MOSS missing the current sampler sigma")
        sigma = float(current.reshape(-1)[0])
        matches = [i for i, s in enumerate(schedule) if abs(sigma - s) <= 1e-6]
        if len(matches) != 1:
            nearest = min(schedule, key=lambda expected: abs(sigma - expected))
            raise RuntimeError(f"solver sigma {sigma:.9g} differs from nearest planned value {nearest:.9g}")
        i = matches[0]
        if x.shape[1] - spatial not in text_lengths or args["pe"].shape[1] != x.shape[1]:
            raise RuntimeError("non-T2I tokens or a different grid encountered in native replay")
        phase = phases.get(i)
        opts[_PHASE] = phase
        trace.evals.append((i, sigma, x.shape[0], x.shape[1], phase))
        return extra["original_block"](args)

    def replay_group(x, pe, args, phase):
        for j in range(start, start + width):
            opts = {**args["transformer_options"], "block_index": j}
            x = model.layers[j](x, args["mod"], pe, opts)
            trace.repeats.append((phase, x.shape[0], x.shape[1]))
        return x

    before_key = "_moss_native_group_before"

    def pool_image(image):
        return F.avg_pool2d(image_grid(image.float(), h, w), 2, 2)

    @torch.no_grad()
    def capture(args, extra):
        options = args["transformer_options"]
        if options[_PHASE] == "layout":
            if before_key in options:
                raise RuntimeError("stale native group input")
            with pause_allocator():
                options[before_key] = pool_image(args["img"][:, :spatial])
        return extra["original_block"](args)

    def propose(target, args, phase):
        pe = args["pe"]
        image = target[:, :spatial]
        if phase == "detail":
            result = replay_group(target.clone(), pe, args, phase)
            return detail_band(result[:, :spatial].float() - image.float(), h, w)

        options = args["transformer_options"]
        text = target[:, spatial:]
        plan = None
        with trace.time_layout("pack_ms", image):
            rope = options.get("rope_options", {}).copy()
            for axis in ("y", "x"):
                rope[f"shift_{axis}"] = rope.get(f"shift_{axis}", 0.0) + 0.5 * (rope.get(f"scale_{axis}", 1.0) != 0)
            shifted = model.rope(h, w, text.shape[1], target.device, {**options, "rope_options": rope})
            if layout_topology == "uniform":
                coarse_grid = pool_image(image)
                if layout_read == "mixed_depth":
                    before = options.pop(before_key, None)
                    if before is None or before.shape != coarse_grid.shape:
                        raise RuntimeError("missing pooled input from this native forward")
                    coarse_grid = torch.lerp(before, coarse_grid, 0.5)
                tokens = image_tokens(coarse_grid).to(target.dtype)
                replay_pe = torch.cat((shifted.index_select(1, pooled_centers(h, w, target.device)), pe[:, spatial:]), dim=1)
            else:
                plan = pack_mixed(image, pe, shifted, (h, w), layout_topology)
                tokens = plan.tokens
                text_pe = pe[:, spatial:].expand(len(image), text.shape[1], *pe.shape[2:])
                replay_pe = torch.cat((plan.rope, text_pe), dim=1)
                if trace.layout is not None:
                    trace.layout.allocations.append((trace.evals[-1][0], tuple(options["cond_or_uncond"]),
                                                     plan.split, plan.merged))
            replay_input = torch.cat((tokens, text), dim=1)
        result = replay_group(replay_input, replay_pe, args, phase)
        with trace.time_layout("expand_ms", image):
            delta = result[:, :tokens.shape[1]].float() - tokens.float()
            if plan is None:
                delta = F.interpolate(image_grid(delta, h // 2, w // 2), size=(h, w),
                                      mode="bilinear", align_corners=False)
            else:
                delta = plan.expand(delta)
        if layout_writer is not None:
            return layout_writer(delta, image, trace.evals[-1][0], options, strength)
        if layout_writeback == "mirror_x":
            delta = delta.flip(-1)
        elif layout_writeback in ("mean_only", "spatial_only"):
            # Split the FP32 proposal independently for each sample and channel.
            mean = delta.mean(dim=(-2, -1), keepdim=True)
            delta = mean.expand_as(delta) if layout_writeback == "mean_only" else delta.sub_(mean)
        return image_tokens(delta)

    @torch.no_grad()
    def revisit(args, extra):
        first = extra["original_block"](args)["img"]
        phase = args["transformer_options"][_PHASE]
        if phase is not None:
            with pause_allocator():
                delta = propose(first, args, phase)
                image = first[:, :spatial]
                if phase == "layout" and layout_writer is not None:
                    if delta is not None:
                        if (delta.shape, delta.dtype, delta.device) != (image.shape, image.dtype, image.device):
                            raise RuntimeError("layout writer must return the native image tensor or None")
                        image.copy_(delta)
                else:
                    image.copy_((image.float() + strength * delta).to(image.dtype))
        return {"img": first}

    patched.set_model_patch_replace(measure, "dit", "single_block", 0)
    if layout_read == "mixed_depth" and "layout" in phases.values():
        patched.set_model_patch_replace(capture, "dit", "single_block", start)
    if phases:
        patched.set_model_patch_replace(revisit, "dit", "single_block", start + width - 1)
    return patched, trace
