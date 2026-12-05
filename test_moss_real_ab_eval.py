import unittest
from types import SimpleNamespace

import torch

from moss_real_ab_eval import (
    attach_probes, check_trace, late_dense_schedule, plan_arms, verify_budgets,
)


class NativeLikePatcher:
    def __init__(self):
        self.replacements = {}

    def get_model_object(self, name):
        assert name == "diffusion_model"
        return SimpleNamespace(layers=range(42))

    def clone(self):
        child = NativeLikePatcher()
        child.replacements.update(self.replacements)
        return child

    def set_model_patch_replace(self, patch, name, kind, index):
        assert (name, kind) == ("dit", "single_block")
        self.replacements[index] = patch

    def forward(self, sigma, batch_size):
        def block(args):
            return {"img": args["img"].add_(1)}

        hidden = torch.zeros(batch_size, 1, 1)
        options = {"sigmas": sigma.expand(batch_size)}
        for index in range(42):
            args = {"img": hidden, "transformer_options": options}
            patch = self.replacements.get(index)
            out = block(args) if patch is None else patch(args, {"original_block": block})
            hidden = out["img"]
        return hidden


class MossProbeTests(unittest.TestCase):
    def test_exact_match_with_batched_or_split_cfg(self):
        native = NativeLikePatcher()
        reports = {}
        for arm in plan_arms(24, 42, 7):
            schedule = torch.linspace(1, 0, arm.steps + 1)
            model, trace = attach_probes(native, arm, schedule, loop_layers=7)
            for i, sigma in enumerate(schedule[:-1]):
                active = ((arm.phase == "high" and i < 12) or
                          (arm.phase == "low" and i >= 12))
                # Alternate joint and split CFG batches.
                for batch in ((2,) if i % 2 == 0 else (1, 1)):
                    out = model.forward(sigma, batch)
                    torch.testing.assert_close(out, torch.full_like(out, 42 + 1.75 * active))
            reports[arm.name] = check_trace(arm, trace, schedule, 7)
        costs = verify_budgets(reports)
        self.assertTrue(costs["T_high_T_low_D_more_matched"])
        self.assertTrue(costs["baseline_D_late_matched"])
        self.assertEqual(costs["cost_by_arm"]["T_high"], 2184)
        self.assertEqual(native.replacements, {})

    def test_refuses_unmatched_plan_or_missing_denoiser_call(self):
        with self.assertRaises(ValueError):
            plan_arms(24, 42, 6)
        arm = plan_arms(12, 42, 7)[0]
        schedule = torch.linspace(1, 0, arm.steps + 1)
        model, trace = attach_probes(NativeLikePatcher(), arm, schedule, loop_layers=7)
        for sigma in schedule[1:-1]:
            model.forward(sigma, 1)
        with self.assertRaisesRegex(RuntimeError, "sigmas differ"):
            check_trace(arm, trace, schedule, 7)

    def test_late_dense_preserves_endpoints_and_step_count(self):
        full = torch.linspace(1, 0, 1001)
        schedule = late_dense_schedule(full, 24)
        self.assertEqual(tuple(schedule.shape), (25,))
        self.assertEqual(schedule[0], full[0])
        self.assertEqual(schedule[-1], full[-1])
        self.assertTrue(bool((schedule[1:] < schedule[:-1]).all()))
        self.assertGreater((schedule[1:-1] < 0.5).sum().item(), 12)


if __name__ == "__main__":
    unittest.main()
