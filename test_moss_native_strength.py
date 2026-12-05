from struct import pack, unpack
import unittest

import torch

from moss_native_strength import (HEADROOM, MODES, RELATIVE_TOLERANCE, MatchedStrengthWriter, StrengthProbe,
                                  cast_back_bracket, match_gain, rms)
from moss_scale_loop import image_tokens
from moss_benchmark_checks import WRITES, validate_strength_case as validate_case


class NativeStrengthTests(unittest.TestCase):
    def setUp(self):
        grid = torch.linspace(-1., 1., 16 * 24).reshape(1, 1, 16, 24)
        self.delta = torch.cat((0.30 + grid, -0.45 + 0.25 * grid), dim=1).repeat(2, 1, 1, 1)
        self.delta[1] *= 1.8
        self.image = image_tokens(self.delta).mul(0.4).add(0.6).to(torch.bfloat16)
        self.options = {"cond_or_uncond": [1, 0]}
        self.phases = {7: "layout"}
        self.probe = StrengthProbe()

    def test_probe_measures_both_branches_without_mutating_native_state(self):
        image, raw = self.image.clone(), self.delta.clone()
        self.assertIsNone(self.probe(self.delta, self.image, 7, self.options, 0.2))
        self.assertTrue(torch.equal(self.image, image))
        self.assertTrue(torch.equal(self.delta, raw))
        rows = self.probe.report(self.phases)
        self.assertEqual([row["cfg_branch"] for row in rows], [0, 1])
        for row, original in zip(rows, reversed(range(2)), strict=True):
            change = (image[original].float() + 0.2 * image_tokens(raw)[original]).to(image.dtype).float() - image[original].float()
            self.assertAlmostEqual(row["aligned"]["applied_rms"], float(change.square().mean().sqrt()), places=6)
            a, b, c = [row[mode]["intended_rms"] ** 2 for mode in MODES]
            self.assertAlmostEqual(a + b, c, places=6)

    def test_modes_share_achieved_strength_even_when_proposals_differ(self):
        self.probe(self.delta, self.image, 7, self.options, 0.2)
        for i, mode in enumerate(MODES):
            with self.subTest(mode=mode):
                writer = MatchedStrengthWriter(self.probe, mode)
                updated = writer(self.delta * (1 + i * 0.2), self.image, 7, self.options, 0.2)
                self.assertEqual(updated.shape, self.image.shape)
                self.assertEqual(updated.dtype, self.image.dtype)
                achieved = rms(updated.float() - self.image.float()).tolist()
                for row, value in zip(writer.report(self.phases), reversed(achieved), strict=True):
                    ref = self.probe.points[(7, row["cfg_branch"])]
                    self.assertEqual(row["target_rms"], HEADROOM * min(ref[m]["applied_rms"] for m in MODES))
                    self.assertEqual(row["applied_rms"], value)
                    self.assertLessEqual(row["relative_error"], RELATIVE_TOLERANCE)
                    self.assertLessEqual(row["gain"], 0.2)

    def test_search_uses_cast_back_rms_instead_of_matching_only_before_cast(self):
        base = torch.full((1, 4, 1), 1., dtype=torch.bfloat16)
        part = torch.tensor([[[[0.49, 0.49], [1.51, 1.51]]]])
        chosen = (base.float() + (1 / 128) * image_tokens(part)).to(base.dtype)
        target = float(rms(chosen.float() - base.float())[0])
        analytic = target / float(rms(part)[0])
        naive = (base.float() + analytic * image_tokens(part)).to(base.dtype)
        self.assertFalse(torch.equal(naive, chosen))
        updated, amount, gain = match_gain(base, part, target, 0.2)
        self.assertTrue(torch.equal(updated, chosen))
        self.assertEqual(amount, target)
        self.assertLessEqual(gain, 0.2)

    def test_cap_reports_unreachable_target_without_amplifying(self):
        base = torch.zeros((1, 4, 1))
        proposal = torch.full((1, 1, 2, 2), 0.1)
        updated, amount, gain = match_gain(base, proposal, 0.04, 0.2)
        self.assertEqual(gain, 0.2)
        self.assertAlmostEqual(amount, 0.02, places=6)
        torch.testing.assert_close(updated, torch.full_like(base, 0.02))

    def test_bracket_identifies_a_gap_in_actual_bf16_updates(self):
        base = torch.full((1, 4, 1), 128., dtype=torch.bfloat16)
        part = torch.full((1, 1, 1, 1), 4.)
        bracket = cast_back_bracket(base, part, 0.6, 0.2)
        below, above = bracket["below"], bracket["above"]
        self.assertEqual(below["applied_rms"], 0.)
        self.assertEqual(above["applied_rms"], 1.)
        self.assertEqual(unpack(">I", pack(">f", above["gain"]))[0] -
                         unpack(">I", pack(">f", below["gain"]))[0], 1)
        self.assertIsNone(cast_back_bracket(base, part, 2., 0.2)["above"])

    def test_anchored_writers_use_measured_mean_rms_on_other_trajectories(self):
        self.probe(self.delta, self.image, 7, self.options, 0.2)
        anchor = MatchedStrengthWriter(self.probe, "mean_only")
        writers = [MatchedStrengthWriter(self.probe, mode, anchor=anchor) for mode in ("aligned", "spatial_only")]
        with self.assertRaisesRegex(RuntimeError, "missing mean-route anchor"):
            writers[0](self.delta, self.image, 7, self.options, 0.2)
        anchor(self.delta, self.image, 7, self.options, 0.2)
        for i, writer in enumerate(writers, 1):
            different = (self.image.float() + 0.03 * i).to(self.image.dtype)
            updated = writer(self.delta * (1 + i * 0.2), different, 7, self.options, 0.2)
            actual = rms(updated.float() - different.float()).tolist()[::-1]
            for row, wanted, observed in zip(writer.report(self.phases), anchor.report(self.phases), actual, strict=True):
                self.assertEqual(row["target_rms"], wanted["applied_rms"])
                self.assertEqual(row["applied_rms"], observed)
                self.assertLessEqual(row["relative_error"], RELATIVE_TOLERANCE)
                self.assertLessEqual(row["gain"], 0.2)

    def test_result_gate_requires_the_real_anchor_without_loosening_the_tolerance(self):
        points = [{"index": 7, "cfg_branch": branch} for branch in range(2)]
        arms = {name: {"executed_block_condition_passes": 2220, "denoiser_evals": 26,
                       "reused_block_condition_passes": 0, "sampling_wait_seconds": 0} for name in WRITES}
        arms["native_reference"]["writeback_strength"] = [
            {**point, **{mode: {"applied_rms": 1.0} for mode in MODES}} for point in points]
        arms["strength_mean"]["writeback_strength"] = [
            dict(point, target_rms=HEADROOM, applied_rms=0.75, gain=0.1) for point in points]
        for name in ("strength_spatial", "strength_full"):
            arms[name]["writeback_strength"] = [dict(point, target_rms=0.75, applied_rms=0.756, gain=0.1)
                                                  for point in points]
        case = {"arms": arms}
        self.assertAlmostEqual(validate_case(case, self.phases), 0.008)
        point = arms["strength_full"]["writeback_strength"][0]
        point["target_rms"] = HEADROOM
        with self.assertRaisesRegex(RuntimeError, "prescribed branch target"):
            validate_case(case, self.phases)
        point.update(target_rms=0.75, applied_rms=0.76)
        with self.assertRaisesRegex(RuntimeError, "missed its RMS target"):
            validate_case(case, self.phases)
        point.update(applied_rms=0.755, gain=0.21)
        with self.assertRaisesRegex(RuntimeError, "fixed-gain ceiling"):
            validate_case(case, self.phases)

    def test_probe_rejects_unknown_branch_and_incomplete_trace(self):
        with self.assertRaisesRegex(RuntimeError, "per native CFG branch"):
            self.probe(self.delta, self.image, 7, {"cond_or_uncond": [0, 0]}, 0.2)
        with self.assertRaisesRegex(RuntimeError, "did not cover"):
            self.probe.report(self.phases)


if __name__ == "__main__":
    unittest.main()
