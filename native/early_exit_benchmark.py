"""Measure sample-level early-exit training across exit-ratio scenarios.

For each of the all-exit, no-exit and partial-exit scenarios the script
records wall time and tracemalloc allocation peaks of one
``train_early_exit_step``, checks its outputs/gradients/parameters against
the independent per-sample reference, reconciles the logical clock
(completion order, per-sample ticks, makespan, in-flight bounds) and asserts
that exiting samples still contribute the gradients of the stages they ran.
Ticks are a logical clock; tracemalloc is Python allocation pressure, not RSS
or device memory.
"""
import argparse
import hashlib
import json
import math
import platform
import statistics
import time
import tracemalloc
from pathlib import Path

from early_exit import (
    WE_OFFSET, ratio_decisions, train_early_exit_step,
    reference_early_exit_step, initialize_early_exit,
)
from training import samples

SCENARIOS = {'all_exit': 1.0, 'no_exit': 0.0, 'partial_exit': 0.4}


def exit_subset_stage0_gradient(p, data, decisions):
    """Recompute the stage-0/early-head gradient using only exiting samples,
    normalized by the FULL batch size exactly as the kernel does. A nonzero
    value proves the exiting samples still back the stages they executed and
    that their terms were not dropped from the global ledger."""
    import math
    d, h = p['inputs'], p['hidden']
    w = p['values']
    n = len(data)
    grad = [0.0] * len(w)
    count = 0
    for identity, x, target in data:
        if not decisions[identity]:
            continue
        count += 1
        a = [math.tanh(sum(w[j * d + k] * x[k] for k in range(d)) + w[d * h + j])
             for j in range(h)]
        pred = sum(w[WE_OFFSET(d, h) + j] * a[j] for j in range(h)) + w[-1]
        dy = 2 * (pred - target) / n
        for j in range(h):
            grad[WE_OFFSET(d, h) + j] += dy * a[j]
        grad[-1] += dy
        for j in range(h):
            dz = dy * w[WE_OFFSET(d, h) + j] * (1 - a[j] * a[j])
            grad[d * h + j] += dz
            for k in range(d):
                grad[j * d + k] += dz * x[k]
    return count, grad


def continue_subset_gradient(p, data, decisions):
    """Recompute the gradient using only continuing samples through both
    stages, again normalized by the full batch size."""
    import math
    d, h = p['inputs'], p['hidden']
    w = p['values']
    n = len(data)
    w1o = d * h + h
    grad = [0.0] * len(w)
    count = 0
    for identity, x, target in data:
        if decisions[identity]:
            continue
        count += 1
        a = [math.tanh(sum(w[j * d + k] * x[k] for k in range(d)) + w[d * h + j])
             for j in range(h)]
        pred = sum(w[w1o + j] * a[j] for j in range(h)) + w[-2]
        dy = 2 * (pred - target) / n
        for j in range(h):
            grad[w1o + j] += dy * a[j]
        grad[-2] += dy
        for j in range(h):
            dz = dy * w[w1o + j] * (1 - a[j] * a[j])
            grad[d * h + j] += dz
            for k in range(d):
                grad[j * d + k] += dz * x[k]
    return count, grad


def measure(run, repeat):
    run()  # warm-up
    wall = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        result = run()
        wall.append((time.perf_counter_ns() - start) / 1e6)
    peaks = []
    for _ in range(repeat):
        tracemalloc.start()
        run()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak)
    return result, {
        'wall_ms': wall, 'median_wall_ms': statistics.median(wall),
        'python_traced_peak_samples_bytes': peaks,
        'python_traced_peak_bytes': max(peaks),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=129)
    parser.add_argument('--microbatch', type=int, default=16)
    parser.add_argument('--repeat', type=int, default=7)
    parser.add_argument('--output', default='public/early-exit-benchmark.json')
    args = parser.parse_args()
    if args.samples <= 0 or args.microbatch <= 0 or args.repeat < 3:
        parser.error('positive samples and microbatch, at least three repetitions required')

    p = initialize_early_exit()
    d, h = p['inputs'], p['hidden']
    data = samples(args.samples)
    ids = [row[0] for row in data]
    scenarios = {}
    for name, ratio in SCENARIOS.items():
        decisions = ratio_decisions(ids, ratio, seed=23)
        result, metrics = measure(
            lambda: train_early_exit_step(p, data, decisions, args.microbatch),
            args.repeat)
        reference = reference_early_exit_step(p, data, decisions, args.microbatch)
        errors = {key: max(abs(a - b) for a, b in zip(result[key], reference[key]))
                  for key in ('outputs', 'gradients', 'parameters')}
        loss_error = abs(result['loss'] - reference['loss'])
        if not all(math.isfinite(v) for v in [*errors.values(), loss_error]) \
                or max(errors.values()) > 1e-12 or loss_error > 1e-12:
            raise RuntimeError(f'early-exit reference mismatch in {name}')
        # Logical clock reconciliation against the independent reference.
        clock_mismatch = [
            rec['sample_id'] for rec, ref_rec in zip(
                result['sample_trace'], reference['sample_trace'])
            if (rec['finish_tick'], rec['latency_ticks'], rec['start_tick'])
            != (ref_rec['finish_tick'], ref_rec['latency_ticks'], ref_rec['start_tick'])]
        if clock_mismatch or result['completion_order'] != reference['completion_order'] \
                or result['makespan_ticks'] != reference['makespan_ticks']:
            raise RuntimeError(f'schedule mismatch in {name}: {clock_mismatch}')
        if result['max_inflight_microbatches'] > 2 \
                or result['max_inflight_samples'] > 2 * args.microbatch:
            raise RuntimeError(f'in-flight bound violated in {name}')
        if len(result['outputs']) != args.samples or result['sample_ids'] != ids:
            raise RuntimeError(f'one-output-per-sample invariant broken in {name}')
        # Independent gradient-provenance audit: recompute each path using
        # only its own samples (full-batch normalization) and confirm the
        # terms are present, nonzero on the executed stages, and that the two
        # disjoint subsets add up parameter-by-parameter to the full ledger.
        exit_count, exit_only_grad = exit_subset_stage0_gradient(p, data, decisions)
        cont_count, cont_only_grad = continue_subset_gradient(p, data, decisions)
        if exit_count != len(result['exit_ids']) or cont_count != len(result['continue_ids']):
            raise RuntimeError(f'subset count mismatch in {name}')
        ledger_gap = max(
            abs((eg + cg) - total) for eg, cg, total in
            zip(exit_only_grad, cont_only_grad, result['gradients']))
        if not math.isfinite(ledger_gap) or ledger_gap > 1e-12:
            raise RuntimeError(f'gradient ledger has missing/extra terms in {name}: {ledger_gap}')
        if exit_count:
            if not any(abs(x) > 0.0 for x in exit_only_grad[:d * h + h]):
                raise RuntimeError(f'exiting samples lost stage-0 gradient in {name}')
            if not any(abs(x) > 0.0 for x in exit_only_grad[WE_OFFSET(d, h):]):
                raise RuntimeError(f'exiting samples lost early-head gradient in {name}')
        # Exiting samples never touch the full head; continuing never touch
        # the early head — verify the disjoint-path invariant directly.
        weo = WE_OFFSET(d, h)
        if any(abs(x) > 0.0 for x in exit_only_grad[d * h + h:d * h + 2 * h]) \
                or abs(exit_only_grad[-2]) > 0.0:
            raise RuntimeError(f'exiting sample wrote a full-head gradient in {name}')
        if any(abs(x) > 0.0 for x in cont_only_grad[weo:weo + h]) \
                or abs(cont_only_grad[-1]) > 0.0:
            raise RuntimeError(f'continuing sample wrote an early-head gradient in {name}')
        # Continuing samples must retain their full-head contribution.
        full_head = result['gradients'][d * h + h:d * h + 2 * h]
        if result['continue_ids'] and not any(abs(x) > 0.0 for x in full_head):
            raise RuntimeError(f'continuing samples lost stage-1 gradient in {name}')
        if not result['continue_ids'] and any(abs(x) > 0.0 for x in full_head):
            raise RuntimeError(f'full-head gradient present with no continuing sample in {name}')
        scenarios[name] = {
            'exit_ratio': ratio,
            'exit_count': len(result['exit_ids']),
            'continue_count': len(result['continue_ids']),
            'measurement': metrics,
            'reference_max_abs_error': errors,
            'reference_loss_abs_error': loss_error,
            'gradient_ledger_gap_max_abs': ledger_gap,
            'exit_subset_stage0_gradient_max_abs': max(
                (abs(x) for x in exit_only_grad[:d * h + h]), default=0.0),
            'exit_subset_early_head_gradient_max_abs': max(
                (abs(x) for x in exit_only_grad[weo:weo + h]), default=0.0),
            'makespan_ticks': result['makespan_ticks'],
            'max_inflight_microbatches': result['max_inflight_microbatches'],
            'max_inflight_samples': result['max_inflight_samples'],
            'schedule_event_count': len(result['schedule_events']),
            'completion_order': result['completion_order'],
            'loss': result['loss'],
        }

    # Makespan ordering: all-exit must not be slower than no-exit.
    if scenarios['all_exit']['makespan_ticks'] > scenarios['no_exit']['makespan_ticks']:
        raise RuntimeError('all-exit makespan exceeds no-exit makespan')

    source = {name: hashlib.sha256(
        Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ('training.py', 'early_exit.py', 'early_exit_benchmark.py')}
    report = {
        'schema': 1,
        'engine': 'Python standard library CPU float64, sample-level early-exit '
                  'two-stage numeric training; single process, synchronous SGD, '
                  'logical virtual-tick schedule (not wall-clock parallelism)',
        'environment': {'python': platform.python_version(),
                        'platform': platform.platform(),
                        'machine': platform.machine()},
        'workload': {'samples': args.samples, 'microbatch': args.microbatch,
                     'inputs': p['inputs'], 'hidden': p['hidden'],
                     'seed_parameters': 7, 'seed_samples': 19,
                     'exit_decision_seed': 23, 'learning_rate': .03},
        'scenarios': scenarios,
        'source_sha256': source,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
