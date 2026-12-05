"""CPU tests for native MOSS contiguous-group replay hooks.

The fake patcher and block runner below emulate only the small ComfyUI surface
that ``moss_native_group`` needs: patch replacement on ``single_block`` layers,
``original_block`` callbacks, and transformer options carrying the current
sampler sigma.  No model weights, GPU, or real ComfyUI process are involved.
"""

import unittest

import torch
import torch.nn.functional as F
from torch import nn

from moss_native_group import attach_group_loop, replay_phases


H, W = 4, 4
SPATIAL = H * W
TEXT_LEN = 3
DIM = 4
DEPTH = 24
START = 18
WIDTH = 6
STRENGTH = 0.2
BATCH = 2


def grid(tokens):
    return tokens.transpose(1, 2).reshape(len(tokens), -1, H, W)


def image_tokens(value):
    return value.flatten(2).transpose(1, 2)


def cell_means(values):
    return F.avg_pool2d(grid(values), 2, 2)


class Call:
    __slots__ = ("img", "pe", "options", "output")

    def __init__(self, img, pe, options, output):
        self.img = img
        self.pe = pe
        self.options = options
        self.output = output


class Layer(nn.Module):
    """Deterministic native block with a token-position dependent update."""

    def __init__(self, index):
        super().__init__()
        self.index = index
        self.calls = []

    def forward(self, img, mod, pe, options):
        if img.ndim != 3 or img.shape[-1] != DIM:
            raise AssertionError(f"unexpected token tensor {tuple(img.shape)}")
        if pe.shape not in ((1, img.shape[1], 1, 1), (len(img), img.shape[1], 1, 1)):
            raise AssertionError(f"unexpected positional embedding {tuple(pe.shape)}")
        positions = pe[:, :, 0, 0].to(img.dtype)[..., None]
        mixed = torch.roll(img, shifts=1, dims=1)
        out = 0.75 * img + 0.25 * mixed + 0.01 * positions + 0.001 * self.index
        self.calls.append(Call(img.detach().clone(), pe.detach().clone(),
                               dict(options), out.detach().clone()))
        return out


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(Layer(i) for i in range(DEPTH))

    def rope(self, h, w, text_len, device, options):
        positions = torch.arange(h * w + text_len, device=device, dtype=torch.float32)
        return positions.reshape(1, h * w + text_len, 1, 1)


class FakePatcher:
    def __init__(self, model):
        self.model = model
        self.patches = {}

    def clone(self):
        other = FakePatcher(self.model)
        other.patches = dict(self.patches)
        return other

    def get_model_object(self, name):
        if name != "diffusion_model":
            raise AssertionError(f"unexpected model object {name!r}")
        return self.model

    def set_model_patch_replace(self, callback, kind, block_type, index):
        if (kind, block_type) != ("dit", "single_block"):
            raise AssertionError(f"unexpected patch target {kind}/{block_type}")
        if index in self.patches:
            raise AssertionError(f"duplicate patch at block {index}")
        self.patches[index] = callback


def make_tokens(seed=11):
    generator = torch.Generator().manual_seed(seed)
    image = torch.randn(BATCH, SPATIAL, DIM, generator=generator)
    text = torch.arange(TEXT_LEN, dtype=torch.float32).reshape(1, TEXT_LEN, 1) * 0.5 + 4.0
    text = text + torch.arange(DIM, dtype=torch.float32) * 0.01
    return torch.cat((image, text.expand(BATCH, TEXT_LEN, DIM)), dim=1)


def make_mod():
    return tuple(torch.full((BATCH, 1, DIM), 0.1 * (i + 1)) for i in range(6))


def run_schedule(patcher, sigmas, tokens, mod, *, hw=(H, W), branch_order=None):
    """Run one toy native forward per sampler evaluation, in block order."""
    model = patcher.get_model_object("diffusion_model")
    pe = model.rope(*hw, TEXT_LEN, torch.device("cpu"), {})
    per_step = []
    for sigma in sigmas[:-1].tolist():
        args = {
            "img": tokens.clone(),
            "mod": mod,
            "pe": pe,
            "transformer_options": {"sigmas": torch.tensor([sigma], dtype=torch.float32)},
        }
        if branch_order is not None:
            args["transformer_options"]["cond_or_uncond"] = branch_order
        outputs = []
        for index in range(DEPTH):
            args["transformer_options"]["block_index"] = index
            callback = patcher.patches.get(index)
            if callback is None:
                args["img"] = model.layers[index](args["img"], args["mod"], args["pe"],
                                                  args["transformer_options"])
            else:
                def original_block(value, index=index):
                    return {"img": model.layers[index](value["img"], value["mod"], value["pe"],
                                                       value["transformer_options"])}
                args["img"] = callback(args, {"original_block": original_block})["img"]
            outputs.append(args["img"].detach().clone())
        per_step.append(outputs)
    return per_step


class NativeGroupTests(unittest.TestCase):
    def setUp(self):
        self.model = DummyModel()
        self.tokens = make_tokens()
        self.mod = make_mod()

    def attach(self, sigmas, phases):
        patcher = FakePatcher(self.model)
        patched, trace = attach_group_loop(
            patcher, sigmas, hw=(H, W), text_lengths={TEXT_LEN}, phases=phases,
            strength=STRENGTH)
        return patcher, patched, trace

    def test_native_no_loop_matches_unpatched_blocks_exactly(self):
        sigmas = torch.tensor([0.95, 0.6, 0.0])
        baseline = run_schedule(FakePatcher(self.model), sigmas, self.tokens, self.mod)
        for layer in self.model.layers:
            layer.calls.clear()

        original = FakePatcher(self.model)
        patched, trace = attach_group_loop(
            original, sigmas, hw=(H, W), text_lengths={TEXT_LEN}, phases={},
            strength=STRENGTH)
        self.assertEqual(original.patches, {})
        self.assertIn(0, patched.patches)

        actual = run_schedule(patched, sigmas, self.tokens, self.mod)
        self.assertEqual(len(actual), len(baseline))
        for expected_step, actual_step in zip(baseline, actual):
            self.assertEqual(len(actual_step), len(expected_step))
            for expected, observed in zip(expected_step, actual_step):
                self.assertTrue(torch.equal(expected, observed),
                                "the measurement patch changed a native block output")

        steps = len(sigmas) - 1
        self.assertEqual([event[0] for event in trace.evals], list(range(steps)))
        self.assertEqual([event[4] for event in trace.evals], [None] * steps)
        self.assertEqual(trace.repeats, [])
        self.assertEqual([len(layer.calls) for layer in self.model.layers], [steps] * DEPTH)

    def test_each_replay_runs_every_original_group_layer_in_order(self):
        sigmas = torch.tensor([0.95, 0.6, 0.4, 0.0])
        _, patched, trace = self.attach(sigmas, {0: "layout", 2: "detail"})
        run_schedule(patched, sigmas, self.tokens, self.mod)

        steps = len(sigmas) - 1
        active = 2
        self.assertEqual(len(trace.evals), steps)
        self.assertEqual([event[4] for event in trace.evals], ["layout", None, "detail"])
        for index, layer in enumerate(self.model.layers):
            expected = steps + (active if START <= index < START + WIDTH else 0)
            self.assertEqual(len(layer.calls), expected, f"wrong call count for block {index}")

        pooled_length = (H // 2) * (W // 2) + TEXT_LEN
        full_length = SPATIAL + TEXT_LEN
        self.assertEqual(trace.repeats,
                         [("layout", BATCH, pooled_length)] * WIDTH
                         + [("detail", BATCH, full_length)] * WIDTH)

        # Calls 1 and 4 are the two replay passes, after the first layout and
        # detail evaluations respectively.
        for call_index in (1, 4):
            replay = [self.model.layers[index].calls[call_index]
                      for index in range(START, START + WIDTH)]
            for previous, current in zip(replay, replay[1:]):
                self.assertTrue(torch.equal(current.img, previous.output),
                                "group replay did not feed each original layer into the next")

    def test_layout_replay_uses_pooled_image_and_first_pass_text(self):
        sigmas = torch.tensor([0.95, 0.0])
        _, patched, _ = self.attach(sigmas, {0: "layout"})
        run_schedule(patched, sigmas, self.tokens, self.mod)

        group = [self.model.layers[index] for index in range(START, START + WIDTH)]
        self.assertEqual([len(layer.calls) for layer in group], [2] * WIDTH)
        target = group[-1].calls[0].output
        replay = group[0].calls[1]

        count = (H // 2) * (W // 2)
        self.assertEqual(replay.img.shape, (BATCH, count + TEXT_LEN, DIM))
        coarse = image_tokens(F.avg_pool2d(grid(target[:, :SPATIAL].float()), 2, 2))
        torch.testing.assert_close(replay.img[:, :count], coarse.to(target.dtype),
                                   rtol=0, atol=0)
        torch.testing.assert_close(replay.img[:, count:], target[:, SPATIAL:],
                                   rtol=0, atol=0)
        self.assertEqual(replay.pe.shape, (1, count + TEXT_LEN, 1, 1))
        original_pe = self.model.rope(H, W, TEXT_LEN, self.tokens.device, {})
        torch.testing.assert_close(replay.pe[:, count:], original_pe[:, SPATIAL:],
                                   rtol=0, atol=0)
        self.assertFalse(torch.equal(target[:, SPATIAL:], self.tokens[:, SPATIAL:]),
                         "the toy group should modify text so this check is meaningful")

    def test_mirrored_layout_changes_only_spatial_writeback(self):
        sigmas = torch.tensor([0.95, 0.0])
        before, proposals, outputs, reports = [], [], [], []
        h, w = H // 2, W // 2
        for mode in ("aligned", "mirror_x"):
            for layer in self.model.layers:
                layer.calls.clear()
            patcher, trace = attach_group_loop(FakePatcher(self.model), sigmas, hw=(H, W),
                                               text_lengths={TEXT_LEN}, phases={0: "layout"},
                                               strength=STRENGTH, layout_writeback=mode)
            step, = run_schedule(patcher, sigmas, self.tokens, self.mod)
            last = self.model.layers[START + WIDTH - 1]
            first = last.calls[0].output
            replay = last.calls[1].output[:, :h * w]
            coarse = self.model.layers[START].calls[1].img[:, :h * w]
            delta = (replay - coarse).transpose(1, 2).reshape(BATCH, DIM, h, w)
            proposal = F.interpolate(delta, size=(H, W), mode="bilinear", align_corners=False)
            routed = proposal if mode == "aligned" else proposal.flip(-1)
            result = step[START + WIDTH - 1]
            # Check the sum, not a residual recovered by subtracting after FP32 rounding.
            expected = first[:, :SPATIAL] + STRENGTH * image_tokens(routed)
            torch.testing.assert_close(result[:, :SPATIAL], expected, atol=0, rtol=0)
            torch.testing.assert_close(result[:, SPATIAL:], first[:, SPATIAL:], atol=0, rtol=0)
            before.append(first)
            proposals.append(proposal)
            outputs.append(result)
            reports.append(trace.report(1, {0: "layout"}, WIDTH))
        torch.testing.assert_close(before[0], before[1], atol=0, rtol=0)
        torch.testing.assert_close(proposals[0], proposals[1], atol=0, rtol=0)
        self.assertGreater((outputs[0] - outputs[1]).abs().max().item(), 1e-5)
        self.assertEqual(reports[0], reports[1])

    def test_component_layout_uses_one_proposal_and_preserves_main_text(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self.check_component_layout(self.tokens.to(dtype))

    def check_component_layout(self, tokens):
        sigmas = torch.tensor([0.95, 0.0])
        phases = {0: "layout"}
        h, w = H // 2, W // 2
        first_pass, raw_proposal, report = None, None, None
        for mode in ("aligned", "mean_only", "spatial_only"):
            for layer in self.model.layers:
                layer.calls.clear()
            patcher, trace = attach_group_loop(FakePatcher(self.model), sigmas, hw=(H, W),
                                               text_lengths={TEXT_LEN}, phases=phases,
                                               strength=STRENGTH, layout_writeback=mode)
            step, = run_schedule(patcher, sigmas, tokens, self.mod)
            last = self.model.layers[START + WIDTH - 1]
            first = last.calls[0].output
            replay = last.calls[1].output[:, :h * w]
            coarse = self.model.layers[START].calls[1].img[:, :h * w]
            delta = (replay.float() - coarse.float()).transpose(1, 2).reshape(BATCH, DIM, h, w)
            proposal = F.interpolate(delta, size=(H, W), mode="bilinear", align_corners=False)
            stats = trace.report(1, phases, WIDTH)
            if first_pass is None:
                first_pass, raw_proposal, report = first, proposal, stats
            torch.testing.assert_close(first, first_pass, atol=0, rtol=0)
            torch.testing.assert_close(proposal, raw_proposal, atol=0, rtol=0)
            self.assertEqual(stats, report)
            mean = raw_proposal.mean(dim=(-2, -1), keepdim=True)
            spatial = raw_proposal - mean
            self.assertGreater(mean.abs().max().item(), 1e-4)
            self.assertGreater(spatial.abs().max().item(), 1e-4)
            torch.testing.assert_close(spatial.mean(dim=(-2, -1)), torch.zeros_like(mean[..., 0, 0]),
                                       atol=4 * torch.finfo(spatial.dtype).eps, rtol=0)
            routed = {"aligned": raw_proposal, "mean_only": mean.expand_as(raw_proposal),
                      "spatial_only": spatial}[mode]
            result = step[START + WIDTH - 1]
            expected = (first_pass[:, :SPATIAL].float() + STRENGTH * image_tokens(routed)).to(tokens.dtype)
            torch.testing.assert_close(result[:, :SPATIAL], expected, atol=0, rtol=0)
            torch.testing.assert_close(result[:, SPATIAL:], first_pass[:, SPATIAL:], atol=0, rtol=0)

    def test_mixed_depth_reads_the_pre_and_post_group_image_but_keeps_the_same_write_site(self):
        sigmas = torch.tensor([0.95, 0.0])
        phases = {0: "layout"}
        tokens = self.tokens.to(torch.bfloat16)
        reports, original, outputs = [], [], []
        for read in ("post", "mixed_depth"):
            for layer in self.model.layers:
                layer.calls.clear()
            patched, trace = attach_group_loop(FakePatcher(self.model), sigmas, hw=(H, W),
                                               text_lengths={TEXT_LEN}, phases=phases,
                                               strength=STRENGTH, layout_read=read)
            step, = run_schedule(patched, sigmas, tokens, self.mod)
            entrance, last = self.model.layers[START], self.model.layers[START + WIDTH - 1]
            pre, post = entrance.calls[0].img, last.calls[0].output
            coarse = cell_means(post[:, :SPATIAL].float())
            if read == "mixed_depth":
                coarse = torch.lerp(cell_means(pre[:, :SPATIAL].float()), coarse, 0.5)
            expected_read = image_tokens(coarse).to(tokens.dtype)
            count = expected_read.shape[1]
            self.assertTrue(torch.equal(entrance.calls[1].img[:, :count], expected_read))
            self.assertTrue(torch.equal(entrance.calls[1].img[:, count:], post[:, SPATIAL:]))
            delta = last.calls[1].output[:, :count].float() - expected_read.float()
            delta = delta.transpose(1, 2).reshape(BATCH, DIM, H // 2, W // 2)
            delta = F.interpolate(delta, (H, W), mode="bilinear", align_corners=False)
            output = step[-1]
            expected = (post[:, :SPATIAL].float() + STRENGTH * image_tokens(delta)).to(tokens.dtype)
            self.assertTrue(torch.equal(output[:, :SPATIAL], expected))
            self.assertTrue(torch.equal(output[:, SPATIAL:], post[:, SPATIAL:]))
            original.append(post)
            outputs.append(output)
            reports.append(trace.report(1, phases, WIDTH))
        self.assertTrue(torch.equal(*original))
        self.assertFalse(torch.equal(*outputs))
        self.assertEqual(*reports)

    def test_mixed_depth_can_observe_without_changing_any_native_token(self):
        sigmas = torch.tensor([0.97, 0.92, 0.87, 0.0])
        phases = {0: "layout", 2: "layout"}
        unpatched = FakePatcher(self.model)
        native = run_schedule(unpatched, sigmas, self.tokens, self.mod)
        patched, trace = attach_group_loop(unpatched, sigmas, hw=(H, W), text_lengths={TEXT_LEN},
                                           phases=phases, layout_read="mixed_depth", layout_writer=lambda *_: None)
        observed = run_schedule(patched, sigmas, self.tokens, self.mod)
        for before, after in zip(native, observed, strict=True):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, after, strict=True)))
        self.assertEqual(trace.report(3, phases, WIDTH)["layout_block_condition_passes"], 2 * WIDTH * BATCH)

    def test_detail_replay_is_full_resolution_and_writes_a_zero_mean_cell_delta(self):
        sigmas = torch.tensor([0.5, 0.0])
        _, patched, _ = self.attach(sigmas, {0: "detail"})
        steps = run_schedule(patched, sigmas, self.tokens, self.mod)

        group = [self.model.layers[index] for index in range(START, START + WIDTH)]
        self.assertEqual([len(layer.calls) for layer in group], [2] * WIDTH)
        self.assertEqual(group[0].calls[1].img.shape, (BATCH, SPATIAL + TEXT_LEN, DIM))
        target = group[-1].calls[0].output
        replay = group[-1].calls[1].output
        self.assertFalse(torch.equal(target, replay))

        raw = replay[:, :SPATIAL].float() - target[:, :SPATIAL].float()
        self.assertGreater(raw.abs().max().item(), 1e-4)
        dispatched = steps[0][START + WIDTH - 1]

        writeback = (dispatched[:, :SPATIAL] - target[:, :SPATIAL]) / STRENGTH
        cells = cell_means(writeback)
        self.assertLess(cells.abs().max().item(), 1e-5,
                        "detail writeback should have a near-zero mean in every 2x2 cell")

        low = F.avg_pool2d(grid(raw), 2, 2).repeat_interleave(2, -2).repeat_interleave(2, -1)
        expected = image_tokens(grid(raw) - low)
        torch.testing.assert_close(dispatched[:, :SPATIAL],
                                   target[:, :SPATIAL] + STRENGTH * expected,
                                   rtol=0, atol=1e-6)
        torch.testing.assert_close(dispatched[:, SPATIAL:], target[:, SPATIAL:],
                                   rtol=0, atol=0)


class ReplayPhaseTests(unittest.TestCase):
    def test_default_counts_are_chosen_from_disjoint_high_and_low_bands(self):
        sigmas = torch.tensor([0.99, 0.95, 0.90, 0.86, 0.75, 0.65,
                               0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
        phases = replay_phases(sigmas)
        schedule = sigmas[:-1].tolist()
        high = {i for i, sigma in enumerate(schedule) if 5 / 6 <= sigma < 1}
        low = {i for i, sigma in enumerate(schedule) if 0 < sigma <= 0.65}
        self.assertFalse(high & low)
        self.assertGreaterEqual(len(high), 3)
        self.assertGreaterEqual(len(low), 4)

        self.assertEqual(sum(value == "layout" for value in phases.values()), 3)
        self.assertEqual(sum(value == "detail" for value in phases.values()), 4)
        self.assertTrue({i for i, value in phases.items() if value == "layout"} <= high)
        self.assertTrue({i for i, value in phases.items() if value == "detail"} <= low)
        self.assertNotIn(len(sigmas) - 1, phases)
        self.assertEqual(replay_phases(sigmas, layout=3, detail=4), phases)

        self.assertEqual(replay_phases(sigmas, layout=0, detail=0), {})
        with self.assertRaises(ValueError):
            replay_phases(sigmas, layout=len(high) + 1, detail=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
