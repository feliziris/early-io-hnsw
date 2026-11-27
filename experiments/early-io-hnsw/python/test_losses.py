"""Numerical and gradient checks for node-ID-aware prefetch losses."""
import math
import unittest

import torch

from losses import (
    soft_first_crossing_loss,
    soft_first_crossing_probabilities,
    weighted_bce_with_tp_delay,
)
from model import HnswLstm
from train import (
    finalize_prefetch_metrics,
    new_prefetch_accumulator,
    update_prefetch_metrics,
)


class DelayLossTests(unittest.TestCase):
    def example(self):
        probabilities = torch.tensor([[[.3, .8], [.9, .4], [.7, .6], [.8, .2]]], dtype=torch.double)
        ids = torch.tensor([[[10, 90], [90, 10], [10, 90], [90, 10]]])
        labels = (ids == 10).double()
        progress = torch.tensor([[.3, .9, 1.2, 1.6]], dtype=torch.double)
        return probabilities.logit().requires_grad_(), labels, progress, ids, torch.tensor([[10, 20]]), torch.tensor([4])

    def test_rank_changes_running_max_and_loss_progress(self):
        args = self.example()
        total, bce, delay = weighted_bce_with_tp_delay(*args, delay_weight=2)
        self.assertAlmostEqual(delay.item(), (.4 + .2) / 8)
        p = args[0].sigmoid(); y = args[1]
        sp = (torch.arange(4, dtype=torch.double) / 3).reshape(1, 4, 1)
        expected = (-y*p.log() - (1+sp)*(1-y)*(1-p).log()).mean()
        self.assertTrue(torch.allclose(bce, expected))
        self.assertTrue(torch.allclose(total, bce + 2*delay))
        changed_progress = list(args)
        changed_progress[2] = torch.full_like(args[2], 123.0)
        changed = weighted_bce_with_tp_delay(*changed_progress, delay_weight=2)
        self.assertTrue(torch.allclose(total, changed[0]))
        gradient = torch.autograd.grad(delay, args[0])[0]
        self.assertTrue(torch.all(gradient[args[3] == 90] == 0))
        self.assertLess(gradient[0, 0, 0].item(), 0)
        self.assertEqual(gradient[0, 3, 1].item(), 0)

    def test_first_entry_padding_and_equal_query_average(self):
        ids = torch.tensor([[[90, -1], [10, 90], [90, 10]], [[10, -1], [10, 90], [10, 90]]])
        p = torch.tensor([[[.8, .99], [.2, .8], [.8, .4]], [[.3, .99], [.99, .9], [.99, .9]]], dtype=torch.double)
        labels = (ids == 10).double()
        args = (p.logit(), labels, torch.zeros(2, 3, dtype=torch.double), ids,
                torch.tensor([[10, 20], [10, 20]]), torch.tensor([3, 1]))
        total, bce, delay = weighted_bce_with_tp_delay(*args)
        self.assertAlmostEqual(delay.item(), ((.6+.2)/6 + .4/2)/2)
        individual = []
        for b in range(2):
            individual.append(weighted_bce_with_tp_delay(*(x[b:b+1] for x in args))[0])
        self.assertTrue(torch.allclose(total, torch.stack(individual).mean()))
        # Invalid -1 slots and padded timesteps do not change either component.
        changed = list(args)
        changed[0] = args[0].clone()
        changed[0][ids < 0] = -20
        changed[0][1, 1:] = -20
        after = weighted_bce_with_tp_delay(*changed)
        for a, b in zip((total, bce, delay), after):
            self.assertTrue(torch.allclose(a, b))

    def test_autograd(self):
        args = self.example()
        self.assertTrue(torch.autograd.gradcheck(
            lambda x: weighted_bce_with_tp_delay(x, *args[1:])[0], (args[0],)))

    def test_weight_zero_and_invalid_settings(self):
        args = self.example()
        total, bce, _ = weighted_bce_with_tp_delay(*args, delay_weight=0)
        self.assertTrue(torch.equal(total, bce))
        for theta in (0, -1, 2, math.nan):
            with self.assertRaises(ValueError):
                weighted_bce_with_tp_delay(*args, threshold=theta)
        with self.assertRaises(ValueError):
            weighted_bce_with_tp_delay(*args, delay_weight=-1)


class SoftFirstCrossingLossTests(unittest.TestCase):
    threshold = 0.5
    temperature = 0.5

    def trigger_logits(self, values):
        trigger = torch.as_tensor(values, dtype=torch.double)
        threshold_logit = math.log(self.threshold / (1 - self.threshold))
        return threshold_logit + self.temperature * torch.logit(trigger)

    def positive_only_loss(self, triggers, fn_cost=1.0):
        logits = self.trigger_logits(triggers).reshape(1, -1, 1)
        time_count = logits.shape[1]
        node_ids = torch.full((1, time_count, 1), 10, dtype=torch.long)
        return soft_first_crossing_loss(
            logits,
            node_ids,
            torch.tensor([[10]]),
            torch.tensor([time_count]),
            threshold=self.threshold,
            temperature=self.temperature,
            gamma_fp=0.0,
            fn_cost=fn_cost,
        )

    def test_immediate_trigger_has_near_zero_delay_and_late_is_larger(self):
        immediate = self.positive_only_loss([1 - 1e-7, 1e-7, 1e-7, 1e-7])[1]
        late = self.positive_only_loss([1e-7, 1e-7, 1e-7, 1 - 1e-7])[1]
        self.assertLess(immediate.item(), 1e-5)
        self.assertGreater(late.item(), immediate.item() + 0.7)

    def test_never_prefetched_positive_receives_fn_cost(self):
        _, delay, _ = self.positive_only_loss([1e-8] * 4, fn_cost=1.7)
        self.assertAlmostEqual(delay.item(), 1.7, places=6)

    def negative_example(self, negative_triggers):
        # Node 90 moves rank 1 -> rank 0, then is removed permanently.
        node_ids = torch.tensor([[[10, 90, 20], [90, 10, 20], [10, 20, 30]]])
        trigger = torch.full((1, 3, 3), 1e-7, dtype=torch.double)
        trigger[0, 0, 1] = negative_triggers[0]
        trigger[0, 1, 0] = negative_triggers[1]
        logits = self.trigger_logits(trigger)
        return soft_first_crossing_loss(
            logits,
            node_ids,
            torch.tensor([[10, 20, 30]]),
            torch.tensor([3]),
            threshold=self.threshold,
            temperature=self.temperature,
            gamma_delay=0.0,
        )

    def test_fp_is_unique_node_probability_across_rank_changes(self):
        low = self.negative_example([1e-7, 1e-7])[2]
        high = self.negative_example([0.8, 0.7])[2]
        self.assertLess(low.item(), 1e-5)
        self.assertAlmostEqual(high.item(), 1 - (1 - 0.8) * (1 - 0.7), places=12)
        self.assertGreater(high.item(), low.item())

    def test_removed_node_and_padding_do_not_contribute(self):
        base = self.negative_example([0.3, 0.4])[2]
        # Timestep 2 contains only final nodes, so changing their logits cannot
        # alter node 90's FP probability after it has left the queue.
        node_ids = torch.tensor([[[10, 90, 20], [90, 10, 20], [10, 20, 30]]])
        trigger = torch.full((1, 3, 3), 1e-7, dtype=torch.double)
        trigger[0, 0, 1], trigger[0, 1, 0] = 0.3, 0.4
        trigger[0, 2] = 1 - 1e-7
        changed = soft_first_crossing_loss(
            self.trigger_logits(trigger), node_ids, torch.tensor([[10, 20, 30]]),
            torch.tensor([3]), threshold=self.threshold,
            temperature=self.temperature, gamma_delay=0.0,
        )[2]
        self.assertTrue(torch.allclose(base, changed))

        padded_logits = self.trigger_logits([1e-7, 1e-7, 1 - 1e-7]).reshape(1, 3, 1)
        padded_ids = torch.tensor([[[10], [10], [90]]])
        _, _, padded_fp = soft_first_crossing_loss(
            padded_logits, padded_ids, torch.tensor([[10]]), torch.tensor([2]),
            threshold=self.threshold, temperature=self.temperature,
        )
        self.assertEqual(padded_fp.item(), 0.0)

    def test_crossing_and_miss_probability_mass_is_one(self):
        logits = torch.tensor(
            [[-4.0, 1.0], [0.0, -2.0], [3.0, 0.5], [-1.0, 4.0]],
            dtype=torch.double,
        )
        present = torch.tensor(
            [[True, False], [True, True], [True, True], [False, True]]
        )
        crossing, miss = soft_first_crossing_probabilities(
            logits, present, threshold=0.37, temperature=0.23
        )
        self.assertTrue(torch.allclose(crossing.sum(0) + miss, torch.ones(2, dtype=torch.double)))
        self.assertTrue(torch.isfinite(crossing).all())
        self.assertTrue(torch.isfinite(miss).all())

    def test_query_without_negative_nodes_has_zero_fp(self):
        _, _, fp = self.positive_only_loss([0.2, 0.3, 0.4])
        self.assertEqual(fp.item(), 0.0)

    def test_finite_loss_and_gradient_reaches_lstm_parameters(self):
        torch.manual_seed(7)
        model = HnswLstm(input_size=12, k=2, hidden_size=8, num_layers=2, dropout=0.0)
        features = torch.randn(2, 4, 12)
        lengths = torch.tensor([4, 3])
        node_ids = torch.tensor([
            [[10, 90], [90, 10], [10, 20], [10, 20]],
            [[30, 91], [30, 40], [40, 30], [-1, -1]],
        ])
        final_ids = torch.tensor([[10, 20], [30, 40]])
        logits = model(features, lengths)
        total, delay, fp = soft_first_crossing_loss(
            logits, node_ids, final_ids, lengths,
            threshold=0.5, temperature=0.5,
        )
        total.backward()
        self.assertTrue(torch.isfinite(torch.stack([total, delay, fp])).all())
        gradients = [parameter.grad for parameter in model.parameters()]
        self.assertTrue(all(gradient is not None for gradient in gradients))
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        self.assertGreater(sum(float(gradient.abs().sum()) for gradient in gradients), 0.0)

    def test_invalid_hyperparameters(self):
        logits = torch.zeros(1, 2, 1)
        node_ids = torch.tensor([[[10], [10]]])
        final_ids = torch.tensor([[10]])
        lengths = torch.tensor([2])
        for kwargs in (
            {"threshold": 0.0}, {"threshold": 1.0}, {"temperature": 0.0},
            {"gamma_delay": -1.0}, {"gamma_fp": -1.0}, {"fn_cost": -1.0},
        ):
            with self.assertRaises(ValueError):
                soft_first_crossing_loss(logits, node_ids, final_ids, lengths, **kwargs)


class PrefetchMetricTests(unittest.TestCase):
    def test_wasted_io_uses_fraction_of_issued_prefetches(self):
        accumulator = new_prefetch_accumulator()
        accumulator.update(tp=3, fp=1, fn=2)
        metrics = finalize_prefetch_metrics(accumulator)
        self.assertEqual(metrics["wasted_io_ratio"], 0.25)
        self.assertEqual(metrics["fp_per_ground_truth"], 0.2)
        self.assertEqual(metrics["prefetch_recall"], 0.6)

    def test_empty_prefetch_denominator_is_safe(self):
        metrics = finalize_prefetch_metrics(new_prefetch_accumulator())
        self.assertEqual(metrics["wasted_io_ratio"], 0.0)

    def test_hard_prefetch_is_unique_node_aware(self):
        probabilities = torch.tensor([[
            [0.1, 0.9],  # final node 10 not yet triggered; negative 90 triggers
            [0.9, 0.8],  # rank change: 90 must not trigger a second time
            [0.9, 0.1],  # final node 20 remains an FN
        ]])
        node_ids = torch.tensor([[[10, 90], [90, 10], [10, 20]]])
        final_ids = torch.tensor([[10, 20]])
        accumulator = new_prefetch_accumulator()
        update_prefetch_metrics(
            accumulator, probabilities, node_ids, final_ids, torch.tensor([3]), 0.5
        )
        metrics = finalize_prefetch_metrics(accumulator)
        self.assertEqual(metrics["prefetch_tp"], 1)
        self.assertEqual(metrics["prefetch_fp"], 1)
        self.assertEqual(metrics["prefetch_fn"], 1)
        self.assertEqual(metrics["tp_decision_delay_mean"], 1.0)
        self.assertEqual(metrics["wasted_io_ratio"], 0.5)
        self.assertEqual(metrics["prefetch_recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
