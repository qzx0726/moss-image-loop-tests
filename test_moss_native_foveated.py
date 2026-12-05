"""Geometry and integration checks for the fixed-budget mixed native replay."""

import unittest

import torch
from torch.nn import functional as F

from moss_native_foveated import choose_tiles, pack_mixed
from moss_native_group import attach_group_loop
from moss_native_strength import apply_gain
from test_moss_native_group import BATCH, DIM, TEXT_LEN, WIDTH, DummyModel, FakePatcher, make_mod, run_schedule


HW = (6, 32)


def positions(hw):
    y, x = torch.meshgrid(*(torch.arange(n, dtype=torch.float32) for n in hw), indexing="ij")
    return torch.stack((y, x), dim=-1).reshape(1, -1, 1, 2)


class PackedLayoutTests(unittest.TestCase):
    def test_wide_mixed_budget_support_and_positions(self):
        h, w = 54, 96
        generator = torch.Generator().manual_seed(723)
        image = torch.randn(2, h * w, 3, generator=generator).to(torch.bfloat16)
        pe = positions((h, w))
        for mode in ("fixed_mixed", "adaptive_mixed"):
            plan = pack_mixed(image, pe, pe + 0.5, (h, w), mode)
            self.assertEqual(tuple(plan.tokens.shape), (2, 1296, 3))
            for row in range(2):
                self.assertEqual([(plan.sizes[row] == side).sum().item() for side in (1, 2, 4)], [312, 906, 78])
                coords = plan.rope[row, :, 0]
                sizes = plan.sizes[row]
                tl = coords - (sizes[:, None] - 1) * 0.5
                torch.testing.assert_close(tl, tl.round(), rtol=0, atol=0)
                canvas = torch.zeros((h, w), dtype=torch.int32)
                raster = image[row].reshape(h, w, 3).float()
                expected = []
                for side, (y, x) in zip(sizes.tolist(), tl.long().tolist(), strict=True):
                    self.assertTrue(0 <= y <= h - side and 0 <= x <= w - side)
                    if y >= 52:
                        self.assertEqual(side, 2)
                    canvas[y:y + side, x:x + side] += 1
                    expected.append(raster[y:y + side, x:x + side].mean(dim=(0, 1)))
                self.assertTrue(torch.equal(canvas, torch.ones_like(canvas)))
                torch.testing.assert_close(plan.tokens[row], torch.stack(expected).to(image.dtype), rtol=0, atol=0)

    def test_exact_local_quota_accounts_for_the_cost_of_merging(self):
        gain = torch.zeros(1, 1, 8, 4)
        gain[..., 0, 2] = 10
        gain[..., 1, 3] = 9
        gain[..., 2, 1] = 8
        # The loudest tile is cheaper to merge; splitting it would cost a much larger merge elsewhere.
        cost = torch.tensor([[[0., 100., 100., 0., 80., 80., 80., 80.]]])
        choice, quadrants = choose_tiles(gain, cost)
        self.assertEqual(choice.tolist(), [[[1, 2, 0, 3]]])
        self.assertEqual(quadrants.tolist(), [[[3, 1]]])

    def test_adaptive_scoring_uses_each_rows_actual_fine_structure(self):
        h, w = HW
        peak = ([(1, 2), (3, 1)], [(4, 0), (7, 3)])
        image = torch.zeros(2, h, w, 1)
        expected = []
        for row, cells in enumerate(peak):
            chosen = []
            for tile, quadrant in cells:
                y, x = 2 * (quadrant // 2), 4 * tile + 2 * (quadrant % 2)
                image[row, y:y + 2, x:x + 2, 0] = torch.tensor([[-3., 3.], [3., -3.]])
                chosen.append(y // 2 * (w // 2) + x // 2)
            expected.append(chosen)
        pe = positions(HW)
        packed = pack_mixed(image.flatten(1, 2), pe, pe + 0.5, HW, "adaptive_mixed")
        self.assertEqual(packed.split.tolist(), expected)
        fixed = pack_mixed(image.flatten(1, 2), pe, pe + 0.5, HW, "fixed_mixed")
        self.assertTrue(torch.equal(fixed.split[0], fixed.split[1]))

    def test_expand_preserves_constants_and_local_fine_residuals(self):
        h, w = HW
        pe = positions(HW)
        plan = pack_mixed(torch.zeros(1, h * w, 1), pe, pe + 0.5, HW, "fixed_mixed")
        shape = (1, h * w // 4, 1)
        self.assertTrue(torch.equal(plan.expand(torch.zeros(shape)), torch.zeros(1, 1, h, w)))
        self.assertTrue(torch.equal(plan.expand(torch.full(shape, 7.)), torch.full((1, 1, h, w), 7.)))
        delta = torch.zeros(shape)
        detail = torch.tensor([[-3., -1.], [1., 3.]])
        delta[0, plan.fine_slots[0, 0], 0] = detail.flatten()
        start = int(plan.split[0, 0])
        y, x = (2 * v for v in divmod(start, w // 2))
        expected = torch.zeros(1, 1, h, w)
        expected[0, 0, y:y + 2, x:x + 2] = detail
        torch.testing.assert_close(plan.expand(delta), expected, rtol=0, atol=0)

        delta.zero_()
        anchor = int(plan.merged[0, 0])
        slot = plan.coarse_slots[0, anchor]
        delta[0, slot, 0] = 5
        y, x = divmod(anchor, w // 2)
        coarse = torch.zeros(1, 1, h // 2, w // 2)
        coarse[0, 0, y:y + 2, x:x + 2] = 5
        expected = F.interpolate(coarse, size=HW, mode="bilinear", align_corners=False)
        torch.testing.assert_close(plan.expand(delta), expected, rtol=0, atol=0)

    def test_mixed_native_hook_writes_only_image_tokens_at_the_original_site(self):
        spatial = HW[0] * HW[1]
        seed = torch.Generator().manual_seed(19)
        tokens = torch.randn(BATCH, spatial + TEXT_LEN, DIM, generator=seed).to(torch.bfloat16)
        mod = tuple(x.to(tokens.dtype) for x in make_mod())
        sigmas = torch.tensor([0.95, 0.])
        reference = run_schedule(FakePatcher(DummyModel()), sigmas, tokens, mod, hw=HW)[0]
        for write in (False, True):
            observed = []

            def writer(delta, image, index, options, strength):
                updated = apply_gain(image, delta, strength)
                observed.append(updated.clone())
                return updated if write else None

            model = DummyModel()
            patcher, trace = attach_group_loop(FakePatcher(model), sigmas, hw=HW, text_lengths=[TEXT_LEN],
                                               phases={0: "layout"}, layout_topology="adaptive_mixed",
                                               layout_writer=writer, profile_layout=True)
            actual = run_schedule(patcher, sigmas, tokens, mod, hw=HW, branch_order=(1, 0))[0]
            for got, want in zip(actual[:-1], reference[:-1], strict=True):
                self.assertTrue(torch.equal(got, want))
            self.assertTrue(torch.equal(actual[-1][:, spatial:], reference[-1][:, spatial:]))
            self.assertFalse(torch.equal(observed[0], reference[-1][:, :spatial]))
            self.assertTrue(torch.equal(actual[-1][:, :spatial], observed[0] if write else reference[-1][:, :spatial]))
            replay = model.layers[-WIDTH].calls[1]
            self.assertTrue(torch.equal(replay.img[:, spatial // 4:], reference[-1][:, spatial:]))
            self.assertEqual(trace.repeats, [("layout", BATCH, spatial // 4 + TEXT_LEN)] * WIDTH)
            profile = trace.layout.report()
            self.assertEqual([p["cfg_branch"] for p in profile["allocations"]], [1, 0])

    def test_mixed_topology_refuses_another_read_or_an_unaligned_grid(self):
        for hw, read in ((HW, "mixed_depth"), ((8, 24), "post")):
            with self.assertRaises(ValueError):
                attach_group_loop(FakePatcher(DummyModel()), torch.tensor([0.95, 0.]), hw=hw, text_lengths=[TEXT_LEN],
                                  phases={0: "layout"}, layout_topology="fixed_mixed", layout_read=read)


if __name__ == "__main__":
    unittest.main()
