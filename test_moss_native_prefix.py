"""Check exact prefix reuse and native-call accounting without CUDA."""

import unittest

import torch

from moss_native_group import NativeGroupTrace
from moss_native_prefix import PrefixMemo, same_bits


SIGMAS = torch.tensor([0.9999, 0.9, 0.5, 0.0])
SEED = 67
ARMS = ({}, {2: "detail"}, {1: "layout"}, {1: "layout", 2: "detail"})


def run(memo, phases, *, offset=0.):
    trace = NativeGroupTrace(42)
    predict, stats = memo.wrap(trace, phases)
    steps = SIGMAS[:-1].tolist()
    called = []

    def execute(x, sigma, model_options, seed):
        i = steps.index(float(sigma))
        called.append(i)
        phase = phases.get(i)
        for length in (16, 22):
            trace.evals.append((i, float(sigma), 1, length, phase))
            if phase is not None:
                trace.repeats.extend([(phase, 1, length - 9 if phase == "layout" else length)] * 6)
        return x + (len(phase) if phase else 0)

    x = torch.tensor([[7., 9.]]) + offset
    for sigma in SIGMAS[:-1]:
        x = predict(execute, x, sigma.reshape(1), {}, SEED)
    return x, called, stats(), trace.report(3, phases, 6)


class PairedPrefixTests(unittest.TestCase):
    def test_reuse_keeps_logical_counts_and_executes_only_divergent_predictions(self):
        memo = PrefixMemo(SIGMAS, SEED, ARMS)
        expected_steps = ([], [0, 1], [0], [0, 1])
        for phases, expected in zip(ARMS, expected_steps, strict=True):
            direct, _, _, fresh = run(PrefixMemo(SIGMAS, SEED, (phases,)), phases)
            actual, called, (hits, rejected, cost), traced = run(memo, phases)
            self.assertTrue(same_bits(actual, direct))
            self.assertEqual(hits, expected)
            self.assertEqual(rejected, [])
            self.assertEqual(called, [i for i in range(3) if i not in expected])
            self.assertEqual(traced, fresh)
            self.assertEqual(cost[0], 84 * len(hits) + 12 * sum(i in phases for i in hits))
            if phases == ARMS[-1]:
                lengths = (16, 22)
                pooled = (7, 13)
                self.assertEqual(cost[1:], [sum((2 * 42 * sum(n**p for n in lengths),
                                                  6 * sum(n**p for n in pooled))) for p in (1, 2)])

    def test_same_seed_with_different_latent_does_not_reuse(self):
        self.assertFalse(same_bits(torch.tensor([0.]), torch.tensor([-0.])))
        self.assertFalse(same_bits(torch.tensor([1.]), torch.tensor([1.], dtype=torch.float64)))
        memo = PrefixMemo(SIGMAS, SEED, ARMS)
        run(memo, ARMS[0])
        _, called, (hits, rejected, cost), _ = run(memo, ARMS[1], offset=0.125)
        self.assertEqual(called, [0, 1, 2])
        self.assertEqual(hits, [])
        self.assertEqual(rejected, [0, 1])
        self.assertEqual(cost, [0, 0, 0])

    def test_unknown_schedule_or_seed_is_rejected(self):
        for sigma, seed in ((SIGMAS[:1], SEED + 1), (SIGMAS[1:2], SEED)):
            memo = PrefixMemo(SIGMAS, SEED, ARMS)
            predict, _ = memo.wrap(NativeGroupTrace(42), ARMS[0])
            with self.assertRaisesRegex(RuntimeError, "unexpected native evaluation"):
                predict(None, torch.zeros(1), sigma, {}, seed)


if __name__ == "__main__":
    unittest.main()
