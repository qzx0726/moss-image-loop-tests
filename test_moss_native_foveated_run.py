"""Acceptance checks for the native mixed-replay comparison."""

import unittest

from moss_benchmark_checks import ADAPTIVE, FIXED, HEADROOM, REFERENCE, TOPOLOGY, UNIFORM, check_work, dose_error


class FoveatedRunTests(unittest.TestCase):
    def test_all_three_actual_updates_must_match_each_other_not_only_target(self):
        rows = {name: [] for name in TOPOLOGY}
        for branch, reference in enumerate((0.25, 0.375)):
            target = HEADROOM * reference
            common = {"index": 7, "cfg_branch": branch}
            rows[REFERENCE].append(common | {"fixed_gain_rms": reference})
            for name, multiplier in ((UNIFORM, 0.994), (FIXED, 1.), (ADAPTIVE, 1.006)):
                rows[name].append(common | {"target_rms": target, "applied_rms": target * multiplier, "gain": 0.16})
        self.assertGreater(dose_error(rows, {7: "layout"}), 0.01)
        rows[UNIFORM][0]["applied_rms"] = rows[UNIFORM][0]["target_rms"]
        rows[UNIFORM][1]["applied_rms"] = rows[UNIFORM][1]["target_rms"]
        self.assertAlmostEqual(dose_error(rows, {7: "layout"}), 0.006)
        rows[FIXED].reverse()
        with self.assertRaisesRegex(RuntimeError, "CFG branches"):
            dose_error(rows, {7: "layout"})

    def test_physical_budget_is_checked_at_each_token_length(self):
        lengths = [126, 78]
        full = [5184 + x for x in lengths]
        replay = [1296 + x for x in lengths]
        stats = {"executed_block_condition_passes": 2220,
                 "executed_tokens": 1092 * sum(full) + 18 * sum(replay),
                 "executed_attention_pairs": 1092 * sum(x**2 for x in full) + 18 * sum(x**2 for x in replay)}
        check_work(stats, lengths, steps=26, layout_steps=3, prefix="executed_")
        stats["executed_attention_pairs"] += 1
        with self.assertRaisesRegex(RuntimeError, "attention_pairs"):
            check_work(stats, lengths, steps=26, layout_steps=3, prefix="executed_")


if __name__ == "__main__":
    unittest.main()
