"""Measure author client latency inside Ray without changing request policy."""
from __future__ import annotations

from collections import defaultdict
from functools import wraps
import importlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import weakref


LABELS = ('student_interaction', 'student_final', 'judge', 'hybrid_grader')
ENV = 'EDU_QUEUE_METRICS_DIR'
MAX_CALLS_PER_LABEL_PER_WORKER = 262144
AUTHOR_ALIASES = ('eduardo.eduardo_interaction', 'eduardo.metrics.correctness',
                  'eduardo.metrics.judge_quality')
_CUSTOM_SINK_LOCK = threading.Lock()
_CUSTOM_SINKS: dict[str, '_WorkerSink'] = {}


class _Timing:
    def __init__(self, clock):
        self.clock = clock
        self.queued_ns = 0
        self.held_ns = 0
        self.service_ns = 0
        self.attempts = 0
        self.attempt_errors = 0
        self.fallback = 0
        self.call_error = 0


class _TimedSemaphore:
    """Delegate to the same semaphore so ordering and slot ownership stay intact."""

    def __init__(self, inner, timing):
        self.inner = inner
        self.timing = timing

    async def __aenter__(self):
        start = self.timing.clock()
        try:
            result = await self.inner.__aenter__()
        finally:
            self.timing.queued_ns = self.timing.clock() - start
        self.acquired = self.timing.clock()
        return result

    async def __aexit__(self, *exc):
        try:
            return await self.inner.__aexit__(*exc)
        finally:
            self.timing.held_ns = self.timing.clock() - self.acquired


class _WorkerSink:
    """Bound local numeric samples. Never add an exception to the request path."""

    def __init__(self, directory, limit):
        self.path = directory / f'queue-{os.getpid()}-{time.monotonic_ns()}.jsonl'
        self.limit = limit
        self.counts = defaultdict(int)
        self.file = None
        self.disabled = False

    def admit(self, label):
        if self.disabled or self.counts[label] >= self.limit:
            return False
        self.counts[label] += 1
        return True

    def write(self, label, start, end, timing):
        if self.disabled:
            return
        row = [label, start, end, timing.queued_ns, timing.service_ns, timing.held_ns,
               timing.attempts, timing.attempt_errors, timing.fallback, timing.call_error]
        try:
            if self.file is None:
                self.file = self.path.open('x', encoding='ascii', buffering=1)
                weakref.finalize(self, self.file.close)
            self.file.write(json.dumps(row, separators=(',', ':')) + '\n')
        except OSError:
            self.disabled = True


def instrument(original, directory, *, clock=time.monotonic_ns, limit=MAX_CALLS_PER_LABEL_PER_WORKER):
    sink = _WorkerSink(Path(directory), limit)

    @wraps(original)
    async def timed(fn, *args, **kwargs):
        label = kwargs.get('label')
        if label not in LABELS or not sink.admit(label):
            return await original(fn, *args, **kwargs)

        timing = _Timing(clock)
        start = clock()
        semaphore = kwargs.get('semaphore')
        if semaphore is not None:
            kwargs = dict(kwargs, semaphore=_TimedSemaphore(semaphore, timing))

        @wraps(fn)
        async def attempt(*fn_args, **fn_kwargs):
            attempt_start = clock()
            timing.attempts += 1
            try:
                return await fn(*fn_args, **fn_kwargs)
            except BaseException:
                timing.attempt_errors += 1
                raise
            finally:
                timing.service_ns += clock() - attempt_start

        try:
            result = await original(attempt, *args, **kwargs)
            if kwargs.get('use_fallback') and result is kwargs.get('fallback'):
                timing.fallback = 1
            return result
        except BaseException:
            timing.call_error = 1
            raise
        finally:
            sink.write(label, start, clock(), timing)

    timed._eduardo_queue_timing = True
    return timed


def install():
    """Ray worker-process setup hook for the isolated candidate only."""
    directory = Path(os.environ[ENV])
    if not directory.is_absolute() or directory.is_symlink() or not directory.is_dir():
        raise RuntimeError('Invalid private EDU queue metrics directory')
    author = importlib.import_module('eduardo.utils')
    original = author.call_openai_with_retries
    if not getattr(original, '_eduardo_queue_timing', False):
        wrapped = instrument(original, directory)
        author.call_openai_with_retries = wrapped
        # Cover exact aliases if they were loaded before the Ray setup hook.
        for name in AUTHOR_ALIASES:
            caller = sys.modules.get(name)
            if caller is not None and getattr(caller, 'call_openai_with_retries', None) is original:
                caller.call_openai_with_retries = wrapped
    instrument_tutor_generate(directory)


_TUTOR_GEN_LOCK = threading.Lock()
_TUTOR_GEN_SINKS: dict[str, '_TutorGenSink'] = {}


class _TutorGenSink:
    def __init__(self, directory: Path):
        self.path = directory / f'tutor-gen-{os.getpid()}-{time.monotonic_ns()}.jsonl'
        self.file = None
        self.disabled = False

    def write(self, start_ns: int, end_ns: int) -> None:
        if self.disabled:
            return
        row = [int(start_ns), max(int(start_ns), int(end_ns))]
        try:
            with _TUTOR_GEN_LOCK:
                if self.disabled:
                    return
                if self.file is None:
                    self.file = self.path.open('x', encoding='ascii', buffering=1)
                    weakref.finalize(self, self.file.close)
                self.file.write(json.dumps(row, separators=(',', ':')) + '\n')
        except OSError:
            self.disabled = True


def _record_tutor_gen_span(directory: Path | str, start_ns: int, end_ns: int) -> None:
    key = str(directory)
    with _TUTOR_GEN_LOCK:
        sink = _TUTOR_GEN_SINKS.get(key)
        if sink is None:
            sink = _TutorGenSink(Path(directory))
            _TUTOR_GEN_SINKS[key] = sink
    sink.write(start_ns, end_ns)


def close_tutor_gen_sinks() -> None:
    """Close any open tutor-gen file handles (useful in tests on NFS)."""
    with _TUTOR_GEN_LOCK:
        for sink in _TUTOR_GEN_SINKS.values():
            try:
                if sink.file is not None and not sink.file.closed:
                    sink.file.close()
            except Exception:
                pass
        _TUTOR_GEN_SINKS.clear()


def instrument_tutor_generate(directory: Path | str | None = None, *, clock=time.monotonic_ns) -> bool:
    """Wrap EduardoAgentLoop._handle_generating_state to log [start_ns, end_ns] spans without altering flow."""
    raw = str(directory) if directory is not None else os.environ.get(ENV, '').strip()
    if not raw:
        return False
    dpath = Path(raw)
    if not dpath.is_absolute() or dpath.is_symlink() or not dpath.is_dir():
        return False
    try:
        mod = importlib.import_module('eduardo.eduardo_agent_loop')
    except Exception:
        return False
    cls = getattr(mod, 'EduardoAgentLoop', None)
    if cls is None:
        return False
    orig = getattr(cls, '_handle_generating_state', None)
    if orig is None:
        return False
    if getattr(orig, '_eduardo_tutor_gen_timing', False):
        return True

    @wraps(orig)
    async def timed_generate(*args, **kwargs):
        start = clock()
        try:
            return await orig(*args, **kwargs)
        finally:
            _record_tutor_gen_span(dpath, start, clock())

    timed_generate._eduardo_tutor_gen_timing = True
    cls._handle_generating_state = timed_generate
    return True


def record_custom_timing(
    label: str,
    *,
    start_ns: int,
    end_ns: int,
    queued_ns: int = 0,
    service_ns: int = 0,
    held_ns: int = 0,
    attempts: int = 1,
    attempt_errors: int = 0,
    fallback: int = 0,
    call_error: int = 0,
) -> None:
    """Record a single non-author request timing sample when EDU_QUEUE_METRICS_DIR is set."""
    if label not in LABELS:
        return
    raw_dir = os.environ.get(ENV, '').strip()
    if not raw_dir:
        return
    try:
        directory = Path(raw_dir)
        if not directory.is_absolute() or directory.is_symlink() or not directory.is_dir():
            return
        with _CUSTOM_SINK_LOCK:
            sink = _CUSTOM_SINKS.get(raw_dir)
            if sink is None:
                sink = _WorkerSink(directory, MAX_CALLS_PER_LABEL_PER_WORKER)
                _CUSTOM_SINKS[raw_dir] = sink
            if not sink.admit(label):
                return
            timing = _Timing(time.monotonic_ns)
            timing.queued_ns = max(0, int(queued_ns))
            timing.service_ns = max(0, int(service_ns))
            timing.held_ns = max(0, int(held_ns))
            timing.attempts = max(0, int(attempts))
            timing.attempt_errors = max(0, int(attempt_errors))
            timing.fallback = 1 if fallback else 0
            timing.call_error = 1 if call_error else 0
            sink.write(label, max(0, int(start_ns)), max(int(start_ns), int(end_ns)), timing)
    except Exception:
        return


def _percentile_ms(samples, rank):
    if not samples:
        return None
    ix = math.ceil(len(samples) * rank) - 1
    return round(sorted(samples)[ix] / 1e6, 3)


def _valid(row):
    return (isinstance(row, list) and len(row) == 10 and row[0] in LABELS
            and all(type(v) is int and v >= 0 for v in row[1:])
            and row[1] <= row[2] and row[7] <= row[6] and row[8] <= 1 and row[9] <= 1)


def summarize(directory, start_ns, end_ns):
    """Aggregate one local rollout window. Time values are milliseconds.

    Wait is time before the author semaphore acquires. Service totals the time
    spent awaiting OpenAI calls for each logical request, excluding explicit
    retry backoff. Held time includes backoff and applies when a slot is used.
    """
    if start_ns < 0 or end_ns < start_ns:
        raise ValueError('Invalid queue timing window')
    grouped = {label: [] for label in LABELS}
    bad = missing = crossing = 0
    for path in sorted(Path(directory).glob('queue-*.jsonl')):
        if path.is_symlink():
            missing += 1
            continue
        try:
            with path.open('r', encoding='ascii') as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        bad += 1
                        continue
                    if not _valid(row):
                        bad += 1
                        continue
                    if start_ns <= row[1] < end_ns:
                        if row[2] <= end_ns:
                            grouped[row[0]].append(row[3:])
                        else:
                            crossing += 1
        except (OSError, UnicodeError):
            missing += 1
    metrics = {}
    for label, rows in grouped.items():
        data = {
            'calls': len(rows), 'attempts': sum(r[3] for r in rows),
            'attempt_errors': sum(r[4] for r in rows), 'fallbacks': sum(r[5] for r in rows),
            'call_errors': sum(r[6] for r in rows),
        }
        for i, name in enumerate(('wait', 'service', 'held')):
            samples = [r[i] for r in rows if i == 0 or r[3] > 0]
            data[name + '_p50_ms'] = _percentile_ms(samples, 0.5)
            data[name + '_p95_ms'] = _percentile_ms(samples, 0.95)
        metrics[label] = data
    return {'groups': metrics, 'malformed_rows': bad, 'unreadable_files': missing,
            'crossing_window': crossing}


def merge_intervals_ns(spans) -> int:
    """Return total union duration in nanoseconds across [start_ns, end_ns] intervals."""
    clean = sorted((int(s), int(e)) for s, e in spans if int(e) > int(s))
    if not clean:
        return 0
    total = 0
    cur_s, cur_e = clean[0]
    for s, e in clean[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def summarize_gen_breakdown(
    directory,
    *,
    gen_ns_windows=(),
    window_start_ns: int = 0,
    window_end_ns: int = 0,
    gen_total_s: float | None = None,
    student_sleep_wake_s: float | None = None,
) -> dict:
    """Break down the ``gen`` phase into Tutor generation wall-clock time, Student interaction, and sleep/wake."""
    dpath = Path(directory)
    if gen_ns_windows:
        lo = min(int(s) for s, _ in gen_ns_windows)
        hi = max(int(e) for _, e in gen_ns_windows)
    else:
        lo = int(window_start_ns)
        hi = int(window_end_ns)

    tutor_spans: list[tuple[int, int]] = []
    tutor_durs_ns: list[int] = []
    if hi > lo and dpath.is_dir():
        for path in sorted(dpath.glob('tutor-gen-*.jsonl')):
            if path.is_symlink():
                continue
            try:
                with path.open('r', encoding='ascii') as f:
                    for line in f:
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if not (isinstance(row, list) and len(row) == 2 and all(type(v) is int and v >= 0 for v in row)):
                            continue
                        s, e = row[0], row[1]
                        if e < s:
                            continue
                        cs, ce = max(lo, s), min(hi, e)
                        if ce > cs:
                            tutor_spans.append((cs, ce))
                            tutor_durs_ns.append(e - s)
            except (OSError, UnicodeError):
                pass

    student_spans: list[tuple[int, int]] = []
    if hi > lo and dpath.is_dir():
        for path in sorted(dpath.glob('queue-*.jsonl')):
            if path.is_symlink():
                continue
            try:
                with path.open('r', encoding='ascii') as f:
                    for line in f:
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if not _valid(row) or row[0] != 'student_interaction':
                            continue
                        cs, ce = max(lo, row[1]), min(hi, row[2])
                        if ce > cs:
                            student_spans.append((cs, ce))
            except (OSError, UnicodeError):
                pass

    tutor_wall_s = round(merge_intervals_ns(tutor_spans) / 1e9, 4)
    student_wall_s = round(merge_intervals_ns(student_spans) / 1e9, 4)
    tutor_sum_s = round(sum(tutor_durs_ns) / 1e9, 4)
    tutor_mean_ms = round((sum(tutor_durs_ns) / len(tutor_durs_ns)) / 1e6, 3) if tutor_durs_ns else None
    gen_s = round(float(gen_total_s), 4) if isinstance(gen_total_s, (int, float)) and math.isfinite(float(gen_total_s)) else None
    sw_s = round(float(student_sleep_wake_s), 4) if isinstance(student_sleep_wake_s, (int, float)) else None
    return {
        'gen_total_s': gen_s,
        'tutor_gen_wall_s': tutor_wall_s,
        'tutor_gen_ratio_of_gen': round(tutor_wall_s / gen_s, 6) if (gen_s is not None and gen_s > 0) else None,
        'tutor_gen_calls': len(tutor_durs_ns),
        'tutor_gen_call_sum_s': tutor_sum_s,
        'tutor_gen_call_mean_ms': tutor_mean_ms,
        'tutor_gen_call_p50_ms': _percentile_ms(tutor_durs_ns, 0.5),
        'tutor_gen_call_p95_ms': _percentile_ms(tutor_durs_ns, 0.95),
        'student_interaction_wall_s': student_wall_s,
        'student_interaction_calls': len(student_spans),
        'student_sleep_wake_s': sw_s,
    }
