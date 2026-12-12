"""Pro 5000, 0 card, read-only: the facts Stage 0 could not read from cu04.

Prints counts, hashes, key names and library signatures only — never a problem, answer or
dialogue. Nothing is written outside stdout; nothing is downloaded; no GPU is touched.

  python -B -m training.t061_graph_rl.preflight_server_facts [--base ...]

Exit code 0 when every check passes, 2 when the pool disjointness assertion fails, 3 otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as im
import inspect
import json
from pathlib import Path
from typing import Any, Optional, Sequence

from training.t061_graph_rl import hyperparams as hp
from training.t061_graph_rl import pool_guard as pg

CHECKS = {"n": 0, "fail": 0}


def ok(name: str, value: Any) -> None:
    CHECKS["n"] += 1
    print(f"{name}: {value}", flush=True)


def bad(name: str, value: Any) -> None:
    CHECKS["n"] += 1
    CHECKS["fail"] += 1
    print(f"{name}: FAIL {value}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def section(title: str) -> None:
    print(f"\n== {title} ==", flush=True)


def versions() -> None:
    section("versions")
    for pkg in ("math-verify", "latex2sympy2-extended", "torch", "pyarrow"):
        try:
            ok(pkg.replace(".", "_"), im.version(pkg))
        except Exception as exc:  # noqa: BLE001
            bad(pkg.replace(".", "_"), f"missing ({type(exc).__name__})")


def t035_run(base: Path) -> None:
    section("t035_stage4_run_meta")
    path = Path(base) / "runs" / Path(hp.T035_STAGE4_RUN).name / "run_meta.json"
    ok("run_meta_path", str(path))
    if not path.is_file():
        bad("run_meta_present", "missing")
        return
    meta = json.loads(path.read_text(encoding="utf-8"))
    layout = meta.get("layout") or {}
    for key in ("reward_mode", "w_bar", "wnorm_w_bar", "lambda_leak", "lambda_len",
                "norm_adv_by_std_in_grpo", "simple_total_attempts", "gated_rebound_max",
                "speedup", "mode", "gpus", "concurrency", "judge_replicas",
                "student_replicas"):
        if key in layout:
            got = layout[key]
            shown = json.dumps(got, sort_keys=True) if isinstance(got, (dict, list)) else got
            want = hp.T035_STAGE4.get(key)
            tag = "" if want is None or want == got else f" (T061 hardcoded {want})"
            ok(f"layout_{key}", f"{shown}{tag}")
    for key in ("total_steps", "save_freq", "test_freq", "keep_ckpts", "ckpt_dir", "started_at"):
        if key in meta:
            ok(f"meta_{key}", meta[key])


def parquet(base: Path) -> tuple[Optional[set], Optional[set]]:
    section("parquet")
    data = Path(base) / "data" / "routeA2_t035"
    ids = {}
    for name, want in hp.EXPECTED_PARQUET_SHA256.items():
        p = data / name
        if not p.is_file():
            bad(f"parquet_{name}", "missing")
            continue
        got = sha256_file(p)
        (ok if got == want else bad)(f"parquet_{name}_sha256", f"{got[:16]}…")
        ids[name] = pg.load_parquet_source_ids(p)
        ok(f"parquet_{name}_ids", len(ids[name]))
    return ids.get("train.parquet"), ids.get("val.parquet")


def locate_t026(base: Path) -> tuple[Optional[Path], Optional[Path]]:
    section("t026_originals")
    ok("t026_data_dir_hint", str(Path(base) / "data" / "routeA2_t035"))
    hits = []
    root = Path(base) / "data"
    if root.is_dir():
        candidates = sorted(root.glob("**/train.parquet")) + sorted(root.glob("**/val.parquet"))
        for p in candidates[:40]:
            try:
                if sha256_file(p) in hp.EXPECTED_T026_PARQUET_SHA256.values():
                    hits.append(p)
            except OSError:
                continue
    ok("t026_matches", len(hits))
    for h in hits[:4]:
        ok("t026_path", str(h))
    train_p = next((p for p in hits if p.name == "train.parquet"), None)
    val_p = next((p for p in hits if p.name == "val.parquet"), None)
    return train_p, val_p


def dev_sets(base: Path, train_ids: Optional[set], dev100: Optional[set]) -> tuple[Optional[set], Optional[set]]:
    section("dev_sets")
    dev500_path = Path(base) / "runs" / "t054_w2_inventory_v1" / "dev500_ids.jsonl"
    ok("dev500_path", str(dev500_path))
    dev500 = None
    if dev500_path.is_file():
        try:
            dev500 = pg.load_jsonl_ids(dev500_path)
            ok("dev500_ids", len(dev500))
        except Exception as exc:  # noqa: BLE001
            bad("dev500_ids", f"{type(exc).__name__}: {exc}")
    else:
        bad("dev500_present", "missing")
    if dev100 is not None:
        ok("dev100_ids", len(dev100))
    if train_ids is not None and dev500 is not None and dev100 is not None:
        for key, a, b in (("train_dev500", train_ids, dev500),
                          ("train_dev100", train_ids, dev100),
                          ("dev500_dev100", dev500, dev100)):
            c = pg.overlap_counts(a, b)
            (ok if c["n_common"] == 0 else bad)(f"overlap_{key}", c["n_common"])
        ok("pool_minus_dev500", len(train_ids - dev500))
        ok("pool_minus_dev500_dev100", len(train_ids - dev500 - dev100))
        try:
            pg.guard_all(train_ids=train_ids, dev500_ids=dev500, dev100_ids=dev100)
            ok("pool_disjoint", "all 0")
        except pg.PoolOverlapError as exc:
            bad("pool_disjoint", str(exc))
            raise SystemExit(2)
    return dev500, dev100


def extra_info_keys(base: Path) -> None:
    section("extra_info_keys")
    p = Path(base) / "data" / "routeA2_t035" / "train.parquet"
    if not p.is_file():
        bad("extra_info_keys", "train.parquet missing")
        return
    try:
        import pyarrow.parquet as pq
    except Exception as exc:  # noqa: BLE001
        bad("extra_info_keys", f"pyarrow missing ({type(exc).__name__})")
        return
    row = pq.ParquetFile(str(p)).read_row_group(0, columns=["extra_info"]).column(0)[0].as_py()
    ok("extra_info_key_count", len(row))
    ok("extra_info_keys", ",".join(sorted(row)))


def interaction(base: Path) -> None:
    section("interaction_config")
    p = Path(base) / "source" / "EduardoRL" / "eduardo" / "eduardo_interaction_config.yaml"
    ok("path", str(p))
    if not p.is_file():
        bad("interaction_present", "missing")
        return
    try:
        import yaml

        obj = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        bad("interaction_parse", f"{type(exc).__name__}: {exc}")
        return
    rows = (obj or {}).get("interaction") or []
    cfg = (rows[0] or {}).get("config") or {} if rows else {}
    ints = {k: v for k, v in cfg.items() if isinstance(v, int) and not isinstance(v, bool)}
    ok("numeric_keys", json.dumps(ints, sort_keys=True))


def verl_facts() -> None:
    section("verl")
    try:
        import verl
        from verl.trainer.ppo import ray_trainer as rt
    except Exception as exc:  # noqa: BLE001
        bad("verl_import", f"{type(exc).__name__}: {exc}")
        return
    ok("verl_version", getattr(verl, "__version__", "unknown"))
    ok("has_compute_advantage", hasattr(rt, "compute_advantage"))
    if hasattr(rt, "compute_advantage"):
        try:
            ok("compute_advantage_sig", str(inspect.signature(rt.compute_advantage)))
        except (TypeError, ValueError):
            bad("compute_advantage_sig", "unavailable")
    try:
        src = inspect.getsource(rt)
    except OSError:
        bad("verl_source", "unavailable")
        return
    lines = src.splitlines()
    hits = [f"{i + 1}:{ln.strip()[:110]}" for i, ln in enumerate(lines)
            if "compute_advantage(" in ln or "reward_extra_info" in ln and "non_tensor_batch" in ln]
    ok("source_hits", len(hits))
    for h in hits[:10]:
        ok("verl_line", h)


def spine_file() -> None:
    section("spine_file")
    ok("path", str(hp.SPINE_JSONL))
    ok("present", int(Path(hp.SPINE_JSONL).is_file()))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-061 Stage 0 Pro 5000 read-only facts")
    ap.add_argument("--base", type=Path, default=hp.BASE)
    ap.add_argument("--skip-verl", action="store_true")
    a = ap.parse_args(argv)
    base = Path(a.base).resolve()
    ok("base", str(base))
    versions()
    t035_run(base)
    train_ids, dev100 = parquet(base)
    t026_train, t026_val = locate_t026(base)
    if t026_train is not None and train_ids is not None:
        t26 = pg.load_parquet_source_ids(t026_train)
        ok("t026_train_ids", len(t26))
        (ok if t26 == train_ids else bad)("a2_train_same_ids_as_t026", int(t26 == train_ids))
    if t026_val is not None and dev100 is not None:
        v26 = pg.load_parquet_source_ids(t026_val)
        ok("t026_val_ids", len(v26))
        (ok if v26 == dev100 else bad)("a2_val_same_ids_as_t026", int(v26 == dev100))
    try:
        dev_sets(base, train_ids, dev100)
    except SystemExit:
        print("status: FAIL", flush=True)
        print("rc: 2", flush=True)
        print(f"calls: {CHECKS['n']}", flush=True)
        print(f"failures: {CHECKS['fail']}", flush=True)
        return 2
    extra_info_keys(base)
    interaction(base)
    if not a.skip_verl:
        verl_facts()
    spine_file()
    rc = 0 if CHECKS["fail"] == 0 else 3
    print(f"\nstatus: {'OK' if rc == 0 else 'FAIL'}", flush=True)
    print(f"rc: {rc}", flush=True)
    print(f"calls: {CHECKS['n']}", flush=True)
    print(f"failures: {CHECKS['fail']}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
