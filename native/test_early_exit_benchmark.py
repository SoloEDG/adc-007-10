import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class EarlyExitBenchmarkTests(unittest.TestCase):
    def test_report_covers_three_scenarios_and_binds_evidence(self):
        script = Path(__file__).with_name('early_exit_benchmark.py')
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'early-exit.json'
            run = subprocess.run([
                sys.executable, str(script), '--samples', '23', '--microbatch',
                '4', '--repeat', '3', '--output', str(output),
            ], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(output.read_text())

        self.assertEqual(set(report['scenarios']),
                         {'all_exit', 'no_exit', 'partial_exit'})
        total = report['workload']['samples']
        for name, scenario in report['scenarios'].items():
            self.assertEqual(
                scenario['exit_count'] + scenario['continue_count'], total)
            self.assertEqual(len(scenario['completion_order']), total)
            self.assertEqual(len(scenario['measurement']['wall_ms']), 3)
            self.assertGreater(scenario['measurement']['python_traced_peak_bytes'], 0)
            self.assertLessEqual(
                max(scenario['reference_max_abs_error'].values()), 1e-12)
            self.assertLessEqual(scenario['gradient_ledger_gap_max_abs'], 1e-12)
            self.assertLessEqual(scenario['max_inflight_microbatches'], 2)
            self.assertLessEqual(scenario['max_inflight_samples'], 8)

        all_exit = report['scenarios']['all_exit']
        no_exit = report['scenarios']['no_exit']
        partial = report['scenarios']['partial_exit']
        self.assertEqual(all_exit['exit_count'], total)
        self.assertEqual(no_exit['exit_count'], 0)
        self.assertTrue(0 < partial['exit_count'] < total)
        # Exiting samples still fund the stages they executed.
        self.assertGreater(all_exit['exit_subset_stage0_gradient_max_abs'], 0.0)
        self.assertGreater(partial['exit_subset_stage0_gradient_max_abs'], 0.0)
        self.assertEqual(no_exit['exit_subset_stage0_gradient_max_abs'], 0.0)
        # Skipping stage 1 cannot take longer on the logical clock.
        self.assertLessEqual(
            all_exit['makespan_ticks'], no_exit['makespan_ticks'])
        self.assertIn('early_exit.py', report['source_sha256'])
        self.assertIn('training.py', report['source_sha256'])

    def test_nondivisible_tail_batch_runs(self):
        script = Path(__file__).with_name('early_exit_benchmark.py')
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'tail.json'
            run = subprocess.run([
                sys.executable, str(script), '--samples', '17', '--microbatch',
                '5', '--repeat', '3', '--output', str(output),
            ], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(output.read_text())
        for scenario in report['scenarios'].values():
            self.assertLessEqual(
                max(scenario['reference_max_abs_error'].values()), 1e-12)


if __name__ == '__main__':
    unittest.main()
