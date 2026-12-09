import math
import unittest

from early_exit import (
    PARAM_COUNT, WE_OFFSET, W1_OFFSET, initialize_early_exit,
    ratio_decisions, ratio_policy, reference_early_exit_step,
    schedule_early_exit, threshold_policy, train_early_exit_step,
    validate_early_exit,
)
from training import samples


def max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


class EarlyExitKernelTests(unittest.TestCase):
    def setUp(self):
        self.p = initialize_early_exit(3, 5, 7)
        self.data = samples(11, 3, 9)
        self.ids = [row[0] for row in self.data]

    def assert_matches_reference(self, decisions, microbatch, lr=.03):
        got = train_early_exit_step(self.p, self.data, decisions, microbatch, lr)
        ref = reference_early_exit_step(self.p, self.data, decisions, microbatch, lr)
        self.assertAlmostEqual(got['loss'], ref['loss'], places=13)
        self.assertLess(max_abs(got['outputs'], ref['outputs']), 1e-14)
        self.assertLess(max_abs(got['gradients'], ref['gradients']), 1e-13)
        self.assertLess(max_abs(got['parameters'], ref['parameters']), 1e-14)
        # Sample-by-sample logical clock and completion bookkeeping.
        self.assertEqual(got['completion_order'], ref['completion_order'])
        self.assertEqual(got['makespan_ticks'], ref['makespan_ticks'])
        for a, b in zip(got['sample_trace'], ref['sample_trace']):
            for key in ('start_tick', 'stage0_forward_tick', 'stage1_forward_tick',
                        'backward1_tick', 'finish_tick', 'latency_ticks', 'exited'):
                self.assertEqual(a[key], b[key], (key, a['sample_id']))
            self.assertAlmostEqual(a['prediction'], b['prediction'], places=14)
        return got, ref

    def test_all_continue_nobody_exits_matches_reference(self):
        decisions = {i: False for i in self.ids}
        for size in (1, 3, 7, 11):
            got, ref = self.assert_matches_reference(decisions, size)
            self.assertEqual(got['exit_ids'], [])
            self.assertEqual(got['continue_ids'], self.ids)
            # No sample ever touches the early-head gradient path.
            we = WE_OFFSET(3, 5)
            self.assertTrue(all(abs(x) < 1e-15 for x in got['gradients'][we:we + 5]))
            self.assertAlmostEqual(got['gradients'][-1], 0.0)
            # Every sample visits both backward stages.
            stages = {(e['sample'], e['stage']) for e in got['events']
                      if e['phase'] == 'backward'}
            self.assertEqual({i for i, _ in stages}, set(self.ids))

    def test_all_exit_matches_reference_and_skips_stage_one(self):
        decisions = {i: True for i in self.ids}
        for size in (1, 3, 7, 11):
            got, ref = self.assert_matches_reference(decisions, size)
            self.assertEqual(got['exit_ids'], self.ids)
            self.assertEqual(got['continue_ids'], [])
            # Full-head parameters receive no gradient at all.
            w1 = W1_OFFSET(3, 5)
            self.assertTrue(all(abs(x) < 1e-15 for x in got['gradients'][w1:w1 + 5]))
            self.assertAlmostEqual(got['gradients'][-2], 0.0)
            # But the executed stage-0 path still contributes a nonzero ledger.
            self.assertTrue(any(abs(x) > 1e-12 for x in got['gradients'][:3 * 5 + 5]))
            # No stage-1 forward/backward event exists.
            self.assertFalse(any(e.get('stage') == 1 for e in got['events']))

    def test_partial_exit_keeps_every_executed_stage_gradient(self):
        decisions = ratio_decisions(self.ids, 0.4, seed=23)
        self.assertTrue(any(decisions.values()) and not all(decisions.values()))
        for size in (1, 2, 3, 11):
            got, ref = self.assert_matches_reference(decisions, size)
            self.assertEqual(len(got['exit_ids']) + len(got['continue_ids']), len(self.ids))
            # Exiting samples have no stage-1 clock; continuing samples do.
            for rec in got['sample_trace']:
                if rec['exited']:
                    self.assertIsNone(rec['stage1_forward_tick'])
                else:
                    self.assertIsNotNone(rec['stage1_forward_tick'])
            # Both head ledgers are populated; neither path's work is dropped.
            w1, we = W1_OFFSET(3, 5), WE_OFFSET(3, 5)
            self.assertTrue(any(abs(x) > 1e-12 for x in got['gradients'][w1:w1 + 5]))
            self.assertTrue(any(abs(x) > 1e-12 for x in got['gradients'][we:we + 5]))

    def test_each_input_has_exactly_one_final_output_in_original_order(self):
        decisions = ratio_decisions(self.ids, 0.5, seed=4)
        got = train_early_exit_step(self.p, self.data, decisions, 3)
        self.assertEqual(len(got['outputs']), len(self.ids))
        self.assertEqual(got['sample_ids'], self.ids)
        self.assertEqual(len(got['sample_trace']), len(self.ids))
        # An exiting sample's final output equals its early-head prediction.
        for rec in got['sample_trace']:
            if rec['exited']:
                self.assertEqual(rec['prediction'], rec['early_prediction'])

    def test_nondivisible_tail_batch_uses_global_normalization(self):
        decisions = ratio_decisions(self.ids, 0.3, seed=5)
        got, ref = self.assert_matches_reference(decisions, 4)  # 4+4+3 tail
        self.assertEqual([len(c) for c in got['microbatches']], [4, 4, 3])
        self.assertEqual(sum(map(len, got['microbatches'])), 11)

    def test_inflight_resources_never_exceed_two_microbatches(self):
        for ratio in (0.0, 0.25, 0.5, 1.0):
            decisions = ratio_decisions(self.ids, ratio, seed=23)
            for size in (1, 2, 3, 5):
                got = train_early_exit_step(self.p, self.data, decisions, size)
                self.assertLessEqual(got['max_inflight_microbatches'], 2)
                self.assertLessEqual(got['max_inflight_samples'], 2 * size)
                # Ticks are per-device: unique and strictly increasing on each
                # of the four serialized devices (f0/f1/b1/b0).
                device_of = {
                    'stage0_forward': 'f0', 'stage1_forward': 'f1',
                    'early_backward1': 'b1', 'full_backward1': 'b1',
                    'backward0': 'b0',
                }
                per_device = {}
                for e in got['schedule_events']:
                    per_device.setdefault(device_of[e['type']], []).append(e['tick'])
                for ticks in per_device.values():
                    self.assertEqual(ticks, sorted(set(ticks)))

    def test_all_exit_completes_no_later_than_nobody_exit(self):
        none = train_early_exit_step(
            self.p, self.data, {i: False for i in self.ids}, 3)
        full = train_early_exit_step(
            self.p, self.data, {i: True for i in self.ids}, 3)
        self.assertLessEqual(full['makespan_ticks'], none['makespan_ticks'])
        # Exiting samples skip one forward worker, so total tick count drops.
        self.assertLess(len(full['schedule_events']), len(none['schedule_events']))

    def test_completion_order_and_latency_follow_the_schedule(self):
        decisions = ratio_decisions(self.ids, 0.5, seed=8)
        got = train_early_exit_step(self.p, self.data, decisions, 3)
        # finish_tick ordering reproduces completion_order, ties broken by ID.
        ordered = sorted(got['sample_trace'],
                         key=lambda r: (r['finish_tick'], r['sample_id']))
        self.assertEqual([r['sample_id'] for r in ordered], got['completion_order'])
        for rec in got['sample_trace']:
            self.assertEqual(rec['latency_ticks'],
                             rec['finish_tick'] - rec['start_tick'])

    def test_gradient_finite_difference_for_partial_exit(self):
        decisions = ratio_decisions(self.ids, 0.4, seed=1)
        got = train_early_exit_step(self.p, self.data, decisions, 3, lr=0.0)
        for i in range(len(self.p['values'])):
            plus = {**self.p, 'values': self.p['values'].copy()}
            minus = {**self.p, 'values': self.p['values'].copy()}
            plus['values'][i] += 1e-6
            minus['values'][i] -= 1e-6
            lp = reference_early_exit_step(plus, self.data, decisions, 3, 0.0)['loss']
            lm = reference_early_exit_step(minus, self.data, decisions, 3, 0.0)['loss']
            self.assertAlmostEqual(got['gradients'][i], (lp - lm) / 2e-6, places=7)

    def test_twenty_synchronous_updates_stay_aligned(self):
        decisions = ratio_decisions(self.ids, 0.45, seed=2)
        kernel_p = self.p
        for _ in range(20):
            got = train_early_exit_step(kernel_p, self.data, decisions, 4, .03)
            ref = reference_early_exit_step(kernel_p, self.data, decisions, 4, .03)
            for a, b in zip(got['parameters'], ref['parameters']):
                self.assertAlmostEqual(a, b, places=12)
            kernel_p = {**kernel_p, 'values': got['parameters']}

    def test_threshold_policy_decides_from_each_samples_own_result(self):
        # tolerance 0 forces continuation for any nonzero residual; a huge
        # tolerance lets every sample exit.
        strict = train_early_exit_step(self.p, self.data, threshold_policy(0.0), 3)
        relaxed = train_early_exit_step(self.p, self.data, threshold_policy(1e12), 3)
        self.assertEqual(strict['exit_ids'], [])
        self.assertEqual(set(relaxed['exit_ids']), set(self.ids))
        middle = train_early_exit_step(self.p, self.data, threshold_policy(0.02), 3)
        # Whatever the mix, the math still matches the independent reference.
        decisions = dict(zip(middle['sample_ids'], middle['decisions']))
        ref = reference_early_exit_step(self.p, self.data, decisions, 3)
        self.assertLess(max_abs(middle['gradients'], ref['gradients']), 1e-13)

    def test_ratio_policy_marker_matches_explicit_decisions(self):
        marker = train_early_exit_step(
            self.p, self.data, ratio_policy(0.4, seed=23), 3)
        explicit = train_early_exit_step(
            self.p, self.data, ratio_decisions(self.ids, 0.4, 23), 3)
        self.assertEqual(marker['exit_ids'], explicit['exit_ids'])
        self.assertEqual(marker['gradients'], explicit['gradients'])

    def test_ratio_counts_cover_nondivisible_exit_tail(self):
        self.assertEqual(sum(ratio_decisions(self.ids, 0.0).values()), 0)
        self.assertEqual(sum(ratio_decisions(self.ids, 1.0).values()), 11)
        partial = ratio_decisions(self.ids, 0.35)
        self.assertEqual(sum(partial.values()), round(0.35 * 11))

    def test_reordered_inputs_keep_identical_per_sample_math(self):
        decisions = ratio_decisions(self.ids, 0.4, seed=3)
        a = train_early_exit_step(self.p, self.data, decisions, 3)
        reversed_data = list(reversed(self.data))
        b = train_early_exit_step(self.p, reversed_data, decisions, 3)
        map_a = dict(zip(a['sample_ids'], a['outputs']))
        map_b = dict(zip(b['sample_ids'], b['outputs']))
        self.assertEqual(map_a, map_b)
        # Aggregate gradient ledger is order-independent.
        for x, y in zip(a['gradients'], b['gradients']):
            self.assertAlmostEqual(x, y, places=13)

    def test_invalid_arguments_and_samples_are_rejected(self):
        decisions = {i: False for i in self.ids}
        for bad in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                train_early_exit_step(self.p, self.data, decisions, bad)
        with self.assertRaises(ValueError):
            ratio_decisions(self.ids, 1.2)
        with self.assertRaises(ValueError):
            threshold_policy(float('nan'))
        with self.assertRaises(ValueError):
            train_early_exit_step(self.p, self.data, {i: False for i in self.ids[:-1]}, 3)
        bad_data = self.data + self.data  # duplicate IDs
        with self.assertRaises(ValueError):
            train_early_exit_step(self.p, bad_data,
                                  {row[0]: False for row in bad_data}, 3)
        bad_p = {'inputs': 3, 'hidden': 5, 'values': [0.0] * (PARAM_COUNT(3, 5) - 1)}
        with self.assertRaises(ValueError):
            train_early_exit_step(bad_p, self.data, decisions, 3)

    def test_hand_calculated_single_hidden_unit_oracle(self):
        # d=1, h=1: W0,b0,W1,We,b1,be -> 6 parameters, tanh(0)=0 branch.
        p = {'inputs': 1, 'hidden': 1, 'values': [0., 0., 2., 3., 1., 4.]}
        data = [(0, [3.], 0.), (1, [5.], 0.)]
        # Sample 0 exits (early head: be=4); sample 1 continues (full: b1=1).
        decisions = {0: True, 1: False}
        got = train_early_exit_step(p, data, decisions, microbatch=1, lr=.25)
        # tanh(0)=0 => both predictions are the biases; residuals 4 and 1.
        self.assertEqual(got['outputs'], [4., 1.])
        self.assertAlmostEqual(got['loss'], (16. + 1.) / 2)
        # dy per sample = residual (factor 2/n with n=2).
        dy0, dy1 = 4.0, 1.0
        # early head We grad only from sample 0; full W1 grad only from sample 1.
        self.assertAlmostEqual(got['gradients'][WE_OFFSET(1, 1)], dy0 * 0.0)
        self.assertAlmostEqual(got['gradients'][W1_OFFSET(1, 1)], dy1 * 0.0)
        self.assertAlmostEqual(got['gradients'][-1], dy0)   # early bias
        self.assertAlmostEqual(got['gradients'][-2], dy1)   # full bias
        # stage-0: dz = dy * head_weight * 1 (tanh derivative at 0).
        dz0, dz1 = dy0 * 3.0, dy1 * 2.0
        self.assertAlmostEqual(got['gradients'][0], dz0 * 3. + dz1 * 5.)  # W0
        self.assertAlmostEqual(got['gradients'][1], dz0 + dz1)            # b0
        ref = reference_early_exit_step(p, data, decisions, 1, .25)
        for a, b in zip(got['gradients'], ref['gradients']):
            self.assertAlmostEqual(a, b, places=14)


class PureSchedulerTests(unittest.TestCase):
    def test_window_gate_keeps_two_microbatch_bound(self):
        chunks = [[0, 1], [2, 3], [4, 5], [6]]
        decisions = {i: False for i in range(7)}
        sched = schedule_early_exit(chunks, decisions)
        f0 = {e['microbatch']: e['tick'] for e in sched['events']
              if e['type'] == 'stage0_forward'}
        # chunk 2 cannot start before chunk 0 drains; gate holds the window.
        drains = {}
        for e in sched['events']:
            if e['type'] == 'backward0':
                drains[e['microbatch']] = e['tick']
        self.assertGreater(f0[2], drains[0])
        self.assertGreater(f0[3], drains[1])
        self.assertEqual(sched['max_inflight_microbatches'], 2)

    def test_exiting_samples_never_get_stage_one_tick(self):
        chunks = [[0, 1], [2, 3]]
        decisions = {0: True, 1: False, 2: True, 3: False}
        sched = schedule_early_exit(chunks, decisions)
        for identity, rec in sched['per_sample'].items():
            if decisions[identity]:
                self.assertIsNone(rec['stage1_forward_tick'])
            else:
                self.assertIsNotNone(rec['stage1_forward_tick'])


if __name__ == '__main__':
    unittest.main()
