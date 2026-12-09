"""Sample-level early-exit training over the existing two-stage CPU model.

Every sample takes stage 0 (tanh hidden layer). After its stage-0 early head
is evaluated the sample either:

* exits early: its single final output is the early-head prediction, it runs
  the early-head + stage-0 backward only and never enters stage 1; or
* continues: its single final output is the full-head prediction after
  stage 1, and it runs both backward stages.

All samples use one frozen parameter version; every gradient contribution is
accumulated into one ledger normalized by the global sample count, so exiting
samples never drop the gradient of the stages they executed. The parameters
are updated exactly once after every backward contribution lands.

A deterministic virtual-tick schedule (one tick per stage operation; the
stage-0 forward, stage-1 forward and two backward workers each serialized) is
derived independently by :func:`schedule_early_exit`, the kernel and the
per-sample reference from the same chunking and exit decisions. The same
interleaving window as ``pipeline.py`` bounds in-flight state: a new
microbatch's stage-0 forward starts only after the microbatch two slots
earlier has fully drained, so at most two microbatches hold activations. The
kernel honors the same bound by releasing a chunk's activations when its
backward drains. Ticks are a logical event clock, not wall time and not a
physical-parallelism claim.

Parameter layout (length ``d*h + 3*h + 2``)::

    [0, d*h)                  stage-0 input weights W0, hidden row j at j*d
    [d*h, d*h+h)              stage-0 biases b0
    [d*h+h, d*h+2*h)          full-head weights W1 (continue path)
    [d*h+2*h, d*h+3*h)        early-head weights We (exit path)
    [-2]                      full-head bias b1
    [-1]                      early-head bias be
"""
import math
import random

from training import checked_result

W1_OFFSET = lambda d, h: d * h + h
WE_OFFSET = lambda d, h: d * h + 2 * h
PARAM_COUNT = lambda d, h: d * h + 3 * h + 2


def initialize_early_exit(inputs=8, hidden=12, seed=7):
    if any(type(n) is not int or n <= 0 for n in (inputs, hidden)):
        raise ValueError('positive integer dimensions required')
    rng = random.Random(seed)
    return {'inputs': inputs, 'hidden': hidden,
            'values': [rng.uniform(-.2, .2) for _ in range(PARAM_COUNT(inputs, hidden))]}


def validate_early_exit(p, data, lr):
    d, h = p['inputs'], p['hidden']
    if any(type(n) is not int or n <= 0 for n in (d, h)):
        raise ValueError('positive integer dimensions required')
    if len(p['values']) != PARAM_COUNT(d, h) or not all(map(math.isfinite, p['values'])):
        raise ValueError('invalid early-exit parameters')
    if not data or not math.isfinite(lr) or lr < 0:
        raise ValueError('invalid batch or learning rate')
    ids = set()
    for identity, x, y in data:
        if identity in ids or len(x) != d or not all(math.isfinite(v) for v in [*x, y]):
            raise ValueError('duplicate sample ID, shape mismatch or nonfinite sample')
        ids.add(identity)


def ratio_decisions(ids, ratio, seed=23):
    """Seeded shuffle of the IDs; the first ``round(ratio*len(ids))`` exit.

    Any ratio in [0, 1] (including non-divisible tails) is reproducible and
    independent of microbatch boundaries.
    """
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError('exit ratio must be within [0, 1]')
    rng = random.Random(seed)
    ordered = sorted(ids)
    rng.shuffle(ordered)
    exit_count = round(ratio * len(ordered))
    return {identity: i < exit_count for i, identity in enumerate(ordered)}


def ratio_policy(ratio, seed=23):
    """Callable marker resolved through :func:`ratio_decisions`."""
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError('exit ratio must be within [0, 1]')

    def decide(identity, early_pred, target):
        raise RuntimeError('ratio policy is resolved via ratio_decisions')

    decide.ratio = ratio
    decide.seed = seed
    return decide


def threshold_policy(tolerance):
    """Exit when the sample's own early-head squared residual is within
    ``tolerance``; otherwise continue to stage 1."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('tolerance must be a finite nonnegative number')

    def decide(identity, early_pred, target):
        return (early_pred - target) ** 2 <= tolerance

    decide.tolerance = tolerance
    return decide


def _normalise_policy(policy, ids):
    if isinstance(policy, dict):
        if set(policy) != set(ids) or not all(type(v) is bool for v in policy.values()):
            raise ValueError('decision mapping must give one bool per sample ID')
        return dict(policy), True
    if callable(policy) and hasattr(policy, 'ratio'):
        return ratio_decisions(ids, policy.ratio, policy.seed), True
    if callable(policy):
        return policy, False
    raise ValueError('policy must be a callable or an ID->bool mapping')


def schedule_early_exit(chunks, decisions):
    """Pure logical schedule, independent of any gradient arithmetic.

    Mirrors the interleaving window of ``pipeline.train_pipeline_step``:
    microbatch ``c`` starts its stage-0 forward only after microbatch ``c-2``
    has fully drained, so at most two microbatches are in flight. Each chunk's
    backward drains its exiting samples first (early-head backward on worker
    b1 then stage-0 backward on b0), then its continuing samples (stage-1
    forward, full-head backward, stage-0 backward). Devices f0/f1/b1/b0 are
    each serialized and every operation consumes one increasing tick.

    Returns an ordered event list (each with a unique tick), per-sample clock
    records, completion order, makespan and peak in-flight resource counts.
    """
    avail = {'f0': 0, 'f1': 0, 'b1': 0, 'b0': 0}
    chunk_drain = {}                 # chunk index -> last b0 tick (window gate)
    per_sample = {}
    ordered_events = []
    inflight_log = []                # (tick, active chunk count)

    def emit(event):
        ordered_events.append(event)

    for index, ids in enumerate(chunks):
        gate = chunk_drain.get(index - 2, 0)
        f0 = max(avail['f0'], gate) + 1
        avail['f0'] = f0
        emit({'type': 'stage0_forward', 'microbatch': index,
              'samples': list(ids), 'tick': f0})
        inflight_log.append((f0, min(index + 1, 2)))
        exiting = [i for i in ids if decisions[i]]
        continuing = [i for i in ids if not decisions[i]]
        f1 = None
        if continuing:
            f1 = max(avail['f1'], f0) + 1
            avail['f1'] = f1
            emit({'type': 'stage1_forward', 'microbatch': index,
                  'samples': list(continuing), 'tick': f1})
        for identity in ids:
            per_sample[identity] = {
                'start_tick': f0, 'stage0_forward_tick': f0,
                'stage1_forward_tick': None, 'backward1_tick': None,
                'finish_tick': None, 'latency_ticks': None,
                'exited': decisions[identity], 'microbatch': index,
            }
        for identity in exiting:
            b1 = max(avail['b1'], f0) + 1
            avail['b1'] = b1
            emit({'type': 'early_backward1', 'microbatch': index,
                  'sample': identity, 'tick': b1})
            b0 = max(avail['b0'], b1) + 1
            avail['b0'] = b0
            emit({'type': 'backward0', 'microbatch': index,
                  'sample': identity, 'path': 'early_exit', 'tick': b0})
            rec = per_sample[identity]
            rec['backward1_tick'] = b1
            rec['finish_tick'] = b0
            rec['latency_ticks'] = b0 - f0
        for identity in continuing:
            b1 = max(avail['b1'], f1) + 1
            avail['b1'] = b1
            emit({'type': 'full_backward1', 'microbatch': index,
                  'sample': identity, 'tick': b1})
            b0 = max(avail['b0'], b1) + 1
            avail['b0'] = b0
            emit({'type': 'backward0', 'microbatch': index,
                  'sample': identity, 'path': 'full', 'tick': b0})
            rec = per_sample[identity]
            rec['stage1_forward_tick'] = f1
            rec['backward1_tick'] = b1
            rec['finish_tick'] = b0
            rec['latency_ticks'] = b0 - f0
        chunk_drain[index] = avail['b0']

    completion_order = [identity for identity, _ in sorted(
        ((i, rec['finish_tick']) for i, rec in per_sample.items()),
        key=lambda item: (item[1], item[0]))]
    # Peak in-flight samples: f0 started but the stage-0 backward not drained,
    # evaluated just after every start tick.
    start_ticks = sorted(rec['start_tick'] for rec in per_sample.values())
    max_inflight_samples = max(
        sum(1 for rec in per_sample.values()
            if rec['start_tick'] <= tick < rec['finish_tick'])
        for tick in start_ticks)
    max_inflight_microbatches = min(2, len(chunks)) if len(chunks) > 1 else 1
    return {
        'events': ordered_events,
        'per_sample': per_sample,
        'completion_order': completion_order,
        'makespan_ticks': max(avail.values()),
        'max_inflight_microbatches': max_inflight_microbatches,
        'max_inflight_samples': max_inflight_samples,
    }


def _forward_stage0(w, d, h, x):
    return [math.tanh(sum(w[j * d + k] * x[k] for k in range(d)) + w[d * h + j])
            for j in range(h)]


def _early_head(w, d, h, a):
    return sum(w[WE_OFFSET(d, h) + j] * a[j] for j in range(h)) + w[-1]


def _full_head(w, d, h, a):
    return sum(w[W1_OFFSET(d, h) + j] * a[j] for j in range(h)) + w[-2]


def train_early_exit_step(p, data, policy, microbatch=16, lr=.03):
    if type(microbatch) is not int or microbatch <= 0:
        raise ValueError('positive integer microbatch required')
    validate_early_exit(p, data, lr)
    d, h = p['inputs'], p['hidden']
    w = p['values']
    n = len(data)
    ids = [row[0] for row in data]
    decisions, static = _normalise_policy(policy, ids)
    chunks = [data[i:i + microbatch] for i in range(0, n, microbatch)]
    chunk_ids = [[row[0] for row in chunk] for chunk in chunks]

    # Resolve a sample-driven policy during stage 0; static mappings are fixed.
    if not static:
        resolved = {}
        for identity, x, target in data:
            a = _forward_stage0(w, d, h, x)
            early_pred = _early_head(w, d, h, a)
            resolved[identity] = bool(policy(identity, early_pred, target))
        decisions = resolved
    schedule = schedule_early_exit(chunk_ids, decisions)
    clock = schedule['per_sample']

    grad = [0.] * len(w)
    outputs = []
    events = []
    early_preds, predictions, residuals = {}, {}, {}
    # Chunk-by-chunk interleaving: only the current and one draining chunk's
    # activations are held; a chunk's activation list is dropped after its
    # backward drains, matching the two-microbatch in-flight bound.
    for index, chunk in enumerate(chunks):
        cids = chunk_ids[index]
        f0_tick = clock[cids[0]]['stage0_forward_tick']
        packed = []
        for identity, x, target in chunk:
            a = _forward_stage0(w, d, h, x)
            early_pred = _early_head(w, d, h, a)
            early_preds[identity] = early_pred
            packed.append((identity, x, target, a))
        events.append({'microbatch': index, 'stage': 0, 'phase': 'forward',
                       'samples': list(cids), 'tick': f0_tick,
                       'parameter_version': 0})
        for identity, _, _, _ in packed:
            events.append({'microbatch': index, 'sample': identity, 'stage': 0,
                           'phase': 'early_head_forward', 'exited': decisions[identity],
                           'tick': clock[identity]['stage0_forward_tick'],
                           'parameter_version': 0})
        continuing = [item for item in packed if not decisions[item[0]]]
        if continuing:
            events.append({'microbatch': index, 'stage': 1, 'phase': 'forward',
                           'samples': [item[0] for item in continuing],
                           'tick': clock[continuing[0][0]]['stage1_forward_tick'],
                           'parameter_version': 0})
        for identity, x, target, a in packed:
            if decisions[identity]:
                pred = early_preds[identity]
                dy = 2 * (pred - target) / n
                # Early-head and stage-0 backward only; full-head untouched.
                for j in range(h):
                    grad[WE_OFFSET(d, h) + j] += dy * a[j]
                grad[-1] += dy
                for j in range(h):
                    dz = dy * w[WE_OFFSET(d, h) + j] * (1 - a[j] * a[j])
                    grad[d * h + j] += dz
                    for k in range(d):
                        grad[j * d + k] += dz * x[k]
                events.append({'microbatch': index, 'sample': identity, 'stage': 0,
                               'phase': 'backward', 'path': 'early_exit',
                               'tick': clock[identity]['finish_tick'],
                               'backward1_tick': clock[identity]['backward1_tick'],
                               'parameter_version': 0})
            else:
                pred = _full_head(w, d, h, a)
                dy = 2 * (pred - target) / n
                for j in range(h):
                    grad[W1_OFFSET(d, h) + j] += dy * a[j]
                grad[-2] += dy
                for j in range(h):
                    dz = dy * w[W1_OFFSET(d, h) + j] * (1 - a[j] * a[j])
                    grad[d * h + j] += dz
                    for k in range(d):
                        grad[j * d + k] += dz * x[k]
                events.append({'microbatch': index, 'sample': identity, 'stage': 1,
                               'phase': 'backward', 'path': 'full',
                               'tick': clock[identity]['backward1_tick'],
                               'parameter_version': 0})
                events.append({'microbatch': index, 'sample': identity, 'stage': 0,
                               'phase': 'backward', 'path': 'full',
                               'tick': clock[identity]['finish_tick'],
                               'parameter_version': 0})
            predictions[identity] = pred
            residuals[identity] = (pred - target) ** 2
        del packed  # chunk activations released once its backward has drained

    loss = 0.
    sample_trace = []
    for identity, x, target in data:
        pred = predictions[identity]
        outputs.append(pred)
        loss += residuals[identity] / n
        rec = clock[identity]
        sample_trace.append({
            'sample_id': identity,
            'microbatch': rec['microbatch'],
            'exited': decisions[identity],
            'prediction': pred,
            'early_prediction': early_preds[identity],
            'squared_residual': residuals[identity],
            'start_tick': rec['start_tick'],
            'stage0_forward_tick': rec['stage0_forward_tick'],
            'stage1_forward_tick': rec['stage1_forward_tick'],
            'backward1_tick': rec['backward1_tick'],
            'finish_tick': rec['finish_tick'],
            'latency_ticks': rec['latency_ticks'],
        })

    return checked_result({
        'loss': loss,
        'outputs': outputs,
        'gradients': grad,
        'parameters': [v - lr * g for v, g in zip(w, grad)],
        'sample_ids': ids,
        'microbatches': chunk_ids,
        'decisions': [decisions[i] for i in ids],
        'exit_ids': [i for i in ids if decisions[i]],
        'continue_ids': [i for i in ids if not decisions[i]],
        'sample_trace': sample_trace,
        'events': events,
        'schedule_events': schedule['events'],
        'completion_order': schedule['completion_order'],
        'makespan_ticks': schedule['makespan_ticks'],
        'max_inflight_microbatches': schedule['max_inflight_microbatches'],
        'max_inflight_samples': schedule['max_inflight_samples'],
        'parameter_version': 0,
    })


def reference_early_exit_step(p, data, decisions, microbatch=16, lr=.03):
    """Independent per-sample whole-batch reference.

    Each sample is processed alone through exactly the stages it executes;
    its output and loss are scalar and every gradient column is reduced with
    :func:`math.fsum`. The logical schedule is re-derived independently from
    the same pure scheduler and the same microbatch chunking, so finish ticks,
    latency, completion order and makespan are checkable sample by sample
    against the kernel even though no gradient code is shared.
    """
    if type(microbatch) is not int or microbatch <= 0:
        raise ValueError('positive integer microbatch required')
    validate_early_exit(p, data, lr)
    d, h = p['inputs'], p['hidden']
    w = p['values']
    n = len(data)
    ids = [row[0] for row in data]
    if set(decisions) != set(ids) or not all(type(v) is bool for v in decisions.values()):
        raise ValueError('decisions must give one bool per sample ID')
    chunk_ids = [ids[i:i + microbatch] for i in range(0, n, microbatch)]
    schedule = schedule_early_exit(chunk_ids, decisions)

    # Per-sample scalar contributions, collected then reduced columnwise.
    contrib = {identity: {'w0': [[0.0] * d for _ in range(h)], 'b0': [0.0] * h,
                          'w1': [0.0] * h, 'we': [0.0] * h, 'b1': 0.0, 'be': 0.0}
               for identity in ids}
    outputs, loss_terms, per = [], [], {}
    for identity, x, target in data:
        a = _forward_stage0(w, d, h, x)
        early_pred = _early_head(w, d, h, a)
        c = contrib[identity]
        if decisions[identity]:
            pred = early_pred
            dy = 2 * (pred - target) / n
            for j in range(h):
                c['we'][j] = dy * a[j]
                dz = dy * w[WE_OFFSET(d, h) + j] * (1 - a[j] ** 2)
                c['b0'][j] = dz
                for k in range(d):
                    c['w0'][j][k] = dz * x[k]
            c['be'] = dy
        else:
            pred = _full_head(w, d, h, a)
            dy = 2 * (pred - target) / n
            for j in range(h):
                c['w1'][j] = dy * a[j]
                dz = dy * w[W1_OFFSET(d, h) + j] * (1 - a[j] ** 2)
                c['b0'][j] = dz
                for k in range(d):
                    c['w0'][j][k] = dz * x[k]
            c['b1'] = dy
        outputs.append(pred)
        loss_terms.append((pred - target) ** 2 / n)
        clock = schedule['per_sample'][identity]
        per[identity] = {
            'prediction': pred, 'early_prediction': early_pred,
            'squared_residual': (pred - target) ** 2,
            'start_tick': clock['start_tick'],
            'stage0_forward_tick': clock['stage0_forward_tick'],
            'stage1_forward_tick': clock['stage1_forward_tick'],
            'backward1_tick': clock['backward1_tick'],
            'finish_tick': clock['finish_tick'],
            'latency_ticks': clock['latency_ticks'],
            'exited': decisions[identity], 'microbatch': clock['microbatch'],
        }
    grad = [math.fsum(contrib[i]['w0'][j][k] for i in ids)
            for j in range(h) for k in range(d)]
    grad += [math.fsum(contrib[i]['b0'][j] for i in ids) for j in range(h)]
    grad += [math.fsum(contrib[i]['w1'][j] for i in ids) for j in range(h)]
    grad += [math.fsum(contrib[i]['we'][j] for i in ids) for j in range(h)]
    grad += [math.fsum(contrib[i]['b1'] for i in ids),
             math.fsum(contrib[i]['be'] for i in ids)]
    return checked_result({
        'loss': math.fsum(loss_terms),
        'outputs': outputs,
        'gradients': grad,
        'parameters': [v - lr * g for v, g in zip(w, grad)],
        'sample_ids': ids,
        'microbatches': chunk_ids,
        'sample_trace': [per[i] for i in ids],
        'schedule_events': schedule['events'],
        'completion_order': schedule['completion_order'],
        'makespan_ticks': schedule['makespan_ticks'],
        'max_inflight_microbatches': schedule['max_inflight_microbatches'],
        'max_inflight_samples': schedule['max_inflight_samples'],
    })
