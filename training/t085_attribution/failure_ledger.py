"""Failure accounting across restarts (审核单第三节第 7 项).

  - The 1% line uses only calls/failures newly made by THIS run; preserved slots are not re-counted.
  - Totals across all runs are kept in ``failure_ledger.jsonl`` and reported separately.
  - Crossing 1% writes ``ABORT_HOLD.json``. No later run starts until ``FAULT_FIX_NOTE.md`` names
    that hold and states the fault and the fix, so restarting alone cannot clear a stop.
  - Runs killed before reaching a verdict stay on the books: their full-phase failures are summed
    with later attempts of the same phase until that phase finishes or a hold is resolved.
"""
from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import time
from typing import Any

MIN_CALLS_MIDFLIGHT: int = 3000
MIN_FAILURES_MIDFLIGHT: int = 50


class AbortHoldError(RuntimeError):
    """A stop line was crossed, or an earlier stop has no written fault and fix yet."""


def _note_field(text: str, name: str) -> str:
    for line in text.splitlines():
        s = line.strip().lstrip("-*# ").strip()
        for sep in ("：", ":"):
            if s.startswith(name + sep):
                return s[len(name + sep) :].strip()
    return ""


class FailureLedger:
    def __init__(self, run_dir: Path, *, abort_threshold: float = 0.01) -> None:
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / "failure_ledger.jsonl"
        self.hold_path = self.run_dir / "ABORT_HOLD.json"
        self.note_path = self.run_dir / "FAULT_FIX_NOTE.md"
        self.abort_threshold = float(abort_threshold)
        self.run_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}_{os.urandom(3).hex()}"
        # (phase, mode) -> arm -> [calls, failures], this run only
        self.run_counts: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        # (phase, mode) -> [calls, failures] from earlier runs that never finished that phase
        self.pending: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
        self.cumulative = [0, 0]
        self.runs_seen = 0

    # -- file helpers -------------------------------------------------------------------------
    def _append(self, event: dict[str, Any]) -> None:
        self.run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": self.run_id, **event}, ensure_ascii=False) + "\n")

    def _events(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:  # half-written last line of a killed run
                continue
        return out

    # -- lifecycle ----------------------------------------------------------------------------
    def precheck(self) -> None:
        """Before any GPU is used: would ``start_run`` refuse? Resolves nothing and starts no run."""
        if self.hold_path.is_file():
            self._read_resolved_hold_or_raise()
            return  # a written fault and fix clears the earlier failures when the run starts
        probe = FailureLedger(self.run_dir, abort_threshold=self.abort_threshold)
        probe._load_events()
        probe._check_pending()

    def start_run(self) -> None:
        if self.hold_path.is_file():
            self._resolve_hold_or_raise()
        self._load_events()
        self.runs_seen += 1
        self._append({"event": "run_start", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        self._check_pending()

    def _load_events(self) -> None:
        for ev in self._events():
            kind = ev.get("event")
            key = (str(ev.get("phase", "")), str(ev.get("mode", "")))
            if kind == "run_start":
                self.runs_seen += 1
            elif kind == "slot":
                c, f = int(ev["calls"]), int(ev["failures"])
                self.cumulative[0] += c
                self.cumulative[1] += f
                self.pending[key][0] += c
                self.pending[key][1] += f
            elif kind == "phase_ok":
                self.pending.pop(key, None)
            elif kind == "hold_resolved":
                self.pending.clear()

    def _check_pending(self) -> None:
        for (phase, mode) in list(self.pending):
            if phase == "full":
                self._check_across_restarts(phase, mode)

    def _read_resolved_hold_or_raise(self) -> str:
        hold = json.loads(self.hold_path.read_text(encoding="utf-8"))
        hold_id = str(hold["hold_id"])
        note = self.note_path.read_text(encoding="utf-8") if self.note_path.is_file() else ""
        fault, fix = _note_field(note, "故障"), _note_field(note, "修法")
        if _note_field(note, "停报编号") != hold_id or not fault or not fix:
            raise AbortHoldError(
                f"上次停报 {hold_id} 还没写故障和修法，不能续跑。请在 {self.note_path} 写三行："
                f"“停报编号：{hold_id}”“故障：…”“修法：…”"
            )
        return hold_id

    def _resolve_hold_or_raise(self) -> None:
        hold_id = self._read_resolved_hold_or_raise()
        archive = self.run_dir / "abort_holds"
        archive.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.replace(self.note_path, archive / f"{hold_id}.md")
        os.replace(self.hold_path, archive / f"{hold_id}.json")
        self._append({"event": "hold_resolved", "hold_id": hold_id})

    def _hold(self, reason: str) -> None:
        hold = {"hold_id": f"hold_{self.run_id}", "reason": reason}
        tmp = self.hold_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(hold, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.hold_path)
        self._append({"event": "hold", **hold})
        raise AbortHoldError(f"HARD STOP: {reason}")

    # -- counting -----------------------------------------------------------------------------
    def record(self, *, phase: str, mode: str, arm: str, calls: int, failures: int) -> None:
        cell = self.run_counts[(phase, mode)][arm]
        cell[0] += int(calls)
        cell[1] += int(failures)
        self.cumulative[0] += int(calls)
        self.cumulative[1] += int(failures)
        self._append(
            {"event": "slot", "phase": phase, "mode": mode, "arm": arm, "calls": int(calls), "failures": int(failures)}
        )

    def new_totals(self, phase: str, mode: str) -> tuple[int, int]:
        cells = list(self.run_counts[(phase, mode)].values())
        return sum(c[0] for c in cells), sum(c[1] for c in cells)

    def _over(self, calls: int, failures: int) -> bool:
        return calls > 0 and (failures / calls) > self.abort_threshold

    def _check_across_restarts(self, phase: str, mode: str) -> None:
        new_c, new_f = self.new_totals(phase, mode)
        c = self.pending[(phase, mode)][0] + new_c
        f = self.pending[(phase, mode)][1] + new_f
        if c >= MIN_CALLS_MIDFLIGHT and f > MIN_FAILURES_MIDFLIGHT and self._over(c, f):
            self._hold(f"{phase}:{mode} 自上次通过以来技术失败 {f}/{c} = {f / c:.4%} > {self.abort_threshold:.2%}")

    def check_midflight(self, phase: str, mode: str) -> None:
        """Stop early once the denominator is large enough that one bad chunk cannot decide it."""
        c, f = self.new_totals(phase, mode)
        if c >= MIN_CALLS_MIDFLIGHT and f > MIN_FAILURES_MIDFLIGHT and self._over(c, f):
            self._hold(f"{phase}:{mode} 本次新增技术失败 {f}/{c} = {f / c:.4%} > {self.abort_threshold:.2%}")
        self._check_across_restarts(phase, mode)

    def check_pass_end(self, phase: str, mode: str) -> None:
        """Exact 1% line on this run's new calls, overall and per arm."""
        c, f = self.new_totals(phase, mode)
        if self._over(c, f):
            self._hold(f"{phase}:{mode} 本次新增技术失败 {f}/{c} = {f / c:.4%} > {self.abort_threshold:.2%}")
        for arm, (ac, af) in sorted(self.run_counts[(phase, mode)].items()):
            if self._over(ac, af):
                self._hold(f"{phase}:{mode}:{arm} 本次新增技术失败 {af}/{ac} = {af / ac:.4%} > {self.abort_threshold:.2%}")

    def phase_ok(self, phase: str, mode: str) -> None:
        self.pending.pop((phase, mode), None)
        self._append({"event": "phase_ok", "phase": phase, "mode": mode})

    def summary(self) -> dict[str, Any]:
        new_c = sum(self.new_totals(*k)[0] for k in list(self.run_counts))
        new_f = sum(self.new_totals(*k)[1] for k in list(self.run_counts))
        return {
            "run_id": self.run_id,
            "runs_total": self.runs_seen,
            "new_calls": new_c,
            "new_failures": new_f,
            "new_tech_fail_rate": (new_f / new_c) if new_c else 0.0,
            "cumulative_calls": self.cumulative[0],
            "cumulative_failures": self.cumulative[1],
            "cumulative_tech_fail_rate": (self.cumulative[1] / self.cumulative[0]) if self.cumulative[0] else 0.0,
        }
