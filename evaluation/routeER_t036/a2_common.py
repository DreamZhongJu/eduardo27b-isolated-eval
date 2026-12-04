"""T-036 A-2 line (card v2, A2-2 .. A2-5): shared helpers, all CPU and unit-tested.

- adapters: alpha folded into B (scale_adapter); merge an adapter and/or the full-rank delta onto
  any host model (base or repro-A) by canonical names, fp32 add then cast to the host dtype;
  merged models only under /dev/shm.
- transcripts (worker rule 20 + the card's archive section): record check, student_solved_before,
  per-file line count / sha256 manifest, and a loader that refuses split == "dev" for fitting.
- A2-3 decision rules (fixed before results), A2-4 blind export / sealed key / statistics,
  A2-5 branch points and the length filter.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from common_t036 import (
    canonical_name,
    load_peft_adapter,
    paired_bootstrap,
    peft_scaling,
    save_peft_adapter,
    sha256_file,
    write_json_atomic,
    write_sha256_manifest,
)

SHM_ROOT = Path("/dev/shm")
CONDITIONS = ("D0", "D1", "D2", "D3", "D4", "D5", "D6", "DR", "E3", "E4", "E5", "E6")  # DR, E3-E6: card v3 RA-2 / RA-3


# ----------------------------------------------------------------------------- adapters and merges

def scale_adapter(src: Path, dst: Path, alpha: float) -> Dict[str, Any]:
    """Copy a PEFT adapter with B multiplied by alpha (fp32 multiply, stored in B's dtype).
    lora_alpha stays == r, so any loader (vLLM, PEFT) applies exactly alpha * B A."""
    config, factors = load_peft_adapter(src)
    if abs(peft_scaling(config) - 1.0) > 1e-12:
        raise ValueError(f"source adapter scaling {peft_scaling(config)} != 1")
    scaled = {p: ((b.float() * alpha).to(b.dtype), a) for p, (b, a) in factors.items()}
    out = save_peft_adapter(dst, scaled, int(config["r"]), base_model_path=config.get("base_model_name_or_path", ""),
                            dtype=next(iter(factors.values()))[0].dtype)
    write_json_atomic(Path(dst) / "t036_meta.json", {"alpha": alpha, "source": str(src),
                                                     "source_sha256": sha256_file(Path(src) / "adapter_model.safetensors")})
    sums = write_sha256_manifest(out, Path(dst).parent / f"{Path(dst).name}_sha256.txt")
    return {"dir": str(out), "alpha": alpha, "adapter_sha256": sums["adapter_model.safetensors"]}


def _require_shm(out_dir: Path, allow_any_root: bool) -> None:
    if allow_any_root:
        return
    root = SHM_ROOT.resolve()
    if root not in Path(out_dir).resolve().parents:
        raise RuntimeError(f"merged models go to /dev/shm only, got {out_dir}")


def load_full_delta(delta_dir: Path) -> Dict[str, Tuple[Path, str]]:
    """canonical name -> (shard file, key) from the A2-1 full_delta index."""
    idx = json.loads((Path(delta_dir) / "delta.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    return {canonical_name(k): (Path(delta_dir) / f, k) for k, f in idx.items()}


def merge_into(host_dir: Path, out_dir: Path, *, adapter_dir: Optional[Path] = None, adapter_alpha: float = 1.0,
               full_delta_dir: Optional[Path] = None, delta_alpha: float = 1.0,
               allow_any_root: bool = False) -> Dict[str, Any]:
    """Write host + adapter_alpha * scaling * B A (+ delta_alpha * dW_full) as a full HF model dir.

    Matching is by canonical names, so the A-2 adapter (base key spelling) lands on repro-A even if
    its export spells keys differently.  Every sum is fp32, then cast to the host tensor's dtype.
    Non-weight files are copied from the host.  Fails if any adapter/delta tensor finds no host key."""
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    host_dir, out_dir = Path(host_dir), Path(out_dir)
    _require_shm(out_dir, allow_any_root)
    if out_dir.exists():
        raise RuntimeError(f"refusing to overwrite {out_dir}")
    lora: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    scale = 0.0
    if adapter_dir is not None:
        config, factors = load_peft_adapter(adapter_dir)
        scale = adapter_alpha * peft_scaling(config)
        lora = {canonical_name(p + ".weight"): bf for p, bf in factors.items()}
    delta = load_full_delta(full_delta_dir) if full_delta_dir is not None else {}
    out_dir.mkdir(parents=True)
    try:
        for p in sorted(host_dir.iterdir()):
            if p.is_file() and p.suffix != ".safetensors" and not p.name.startswith("."):  # skip hub metadata such as .msc
                shutil.copy2(p, out_dir / p.name)
        seen_l, seen_d, n_changed = set(), set(), 0
        for shard in sorted(host_dir.glob("*.safetensors")):
            tensors = load_file(str(shard))
            for k in list(tensors):
                c = canonical_name(k)
                if c not in lora and c not in delta:
                    continue
                w = tensors[k].float()
                if c in lora:
                    b, a = lora[c]
                    w = w + scale * (b.float() @ a.float())
                    seen_l.add(c)
                if c in delta:
                    f, dk = delta[c]
                    with safe_open(str(f), "pt") as fh:
                        d = fh.get_tensor(dk)
                    if list(d.shape) != list(w.shape):
                        raise RuntimeError(f"delta shape {list(d.shape)} != host {list(w.shape)} for {k}")
                    w = w + delta_alpha * d.float()
                    seen_d.add(c)
                tensors[k] = w.to(tensors[k].dtype)
                n_changed += 1
            save_file(tensors, str(out_dir / shard.name), metadata={"format": "pt"})
            del tensors
        miss = sorted((set(lora) - seen_l) | (set(delta) - seen_d))
        if miss:
            raise RuntimeError(f"{len(miss)} adapter/delta tensors not found in host, e.g. {miss[:3]}")
    except BaseException:  # never leave a half-written model behind
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    return {"changed_tensors": n_changed, "lora_tensors": len(seen_l), "delta_tensors": len(seen_d),
            "adapter_alpha": adapter_alpha if adapter_dir else None, "delta_alpha": delta_alpha if full_delta_dir else None}


# ----------------------------------------------------------------------------- transcripts

RECORD_FIELDS = ("source_id", "condition", "episode", "split", "messages", "posttest", "gates", "score", "turns")
TURN_FIELDS = ("turn", "student_solved_before")
_THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.S)


def last_student_message(messages: Sequence[Dict[str, Any]], tutor_idx: int) -> Optional[str]:
    for m in reversed(messages[:tutor_idx]):
        if m.get("role") == "user":
            return str(m.get("content") or "")
    return None


def student_solved_before(messages: Sequence[Dict[str, Any]], gold: str, verify: Callable[[str, str], bool]) -> List[Dict[str, Any]]:
    """Per tutor (assistant) turn: did the student's previous message already give the correct answer?
    verify(gold, text) -> bool is math-verify in production.  Also carries whether any earlier
    student message did (the field the card asks for is student_solved_before)."""
    out, any_before, turn = [], False, 0
    for i, m in enumerate(messages):
        if m.get("role") == "user":
            continue
        if m.get("role") != "assistant":
            continue
        turn += 1
        prev = last_student_message(messages, i)
        solved = bool(prev) and bool(verify(gold, prev))
        any_before = any_before or solved
        out.append({"turn": turn, "msg_index": i, "student_solved_before": solved, "student_solved_any_before": any_before})
    return out


def math_verify_fn() -> Callable[[str, str], bool]:
    """math-verify 0.8.0 (worker rule 9/10): gold parsed as given, the student message parsed whole."""
    from math_verify import parse, verify  # type: ignore

    def fn(gold: str, text: str) -> bool:
        g, p = parse(gold if "$" in gold or "\\boxed" in gold else f"${gold}$"), parse(text)
        return bool(g) and bool(p) and bool(verify(g, p))
    return fn


def validate_record(rec: Dict[str, Any]) -> List[str]:
    errs = [f"missing {k}" for k in RECORD_FIELDS if k not in rec]
    if rec.get("split") not in ("dev", "train"):
        errs.append(f"split must be dev/train, got {rec.get('split')!r}")
    cond = str(rec.get("condition", ""))
    if not (cond.split(":")[0] in CONDITIONS or cond.startswith("A2-5:")):
        errs.append(f"condition {cond!r} not D0-D6/DR/E3-E6[:rank/alpha] or A2-5:<generator>")
    for t in rec.get("turns") or []:
        errs += [f"turn missing {k}" for k in TURN_FIELDS if k not in t]
    return errs


def write_transcript_manifest(tdir: Path) -> Dict[str, Any]:
    """Per JSONL file: lines and sha256; written next to the files.  No content is read beyond counting."""
    files = {}
    for f in sorted(Path(tdir).glob("**/*.jsonl")):
        with f.open("rb") as fh:
            n = sum(1 for _ in fh)
        files[str(f.relative_to(tdir))] = {"lines": n, "sha256": sha256_file(f), "bytes": f.stat().st_size}
    man = {"files": files, "total_lines": sum(v["lines"] for v in files.values()),
           "total_bytes": sum(v["bytes"] for v in files.values())}
    write_json_atomic(Path(tdir) / "transcripts_manifest.json", man)
    return man


def load_for_fitting(paths: Iterable[Path]) -> List[Dict[str, Any]]:
    """Only split == train may be used to fit ARA or anything else (card: dev is analysis / held-out only)."""
    rows = []
    for p in paths:
        with Path(p).open(encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec.get("split") != "train":
                    raise PermissionError(f"{p}: split={rec.get('split')!r}; dev transcripts may not be used for fitting")
                rows.append(rec)
    return rows


# ----------------------------------------------------------------------------- A2-3 rules (fixed before results)

def mean(xs: Sequence[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def paired_mean_diff(x: Dict[str, float], y: Dict[str, float], **kw) -> Dict[str, float]:
    ids = sorted(set(x) & set(y))
    return {**paired_bootstrap([x[i] - y[i] for i in ids], **kw), "n": len(ids)}


def combo_rules(cond: Dict[str, Any], d0: Dict[str, Any], d1: Dict[str, Any], d2: Dict[str, Any]) -> Dict[str, Any]:
    """Card A2-3 item 5, rules 1-3 for one combination (D4 or D5).  Each arg: {"theta": {pid: theta},
    "gate_fail": rate, "empty": rate, "unfinished": rate}.  Rule 1 is None (reported, not judged)
    when the D1 - D0 interval contains 0."""
    gain = paired_mean_diff(d1["theta"], d0["theta"])
    vs_d1 = paired_mean_diff(cond["theta"], d1["theta"])
    r1: Optional[bool]
    if gain["lo"] <= 0.0 <= gain["hi"]:
        r1 = None
    else:
        r1 = vs_d1["mean"] >= -0.2 * gain["mean"]
    r2 = cond["gate_fail"] <= (d1["gate_fail"] + d2["gate_fail"]) / 2.0
    r3 = (cond["empty"] - d1["empty"] <= 0.05) and (cond["unfinished"] - d1["unfinished"] <= 0.05)
    return {"rule1_transfer_kept": r1, "rule2_norms_better": r2, "rule3_no_new_problem": r3,
            "rules_1_3_met": (r1 is not False) and r2 and r3, "d1_minus_d0": gain, "combo_minus_d1": vs_d1,
            "theta_mean": mean(list(cond["theta"].values()))}


def choose_blind_combo(d4: Dict[str, Any], d5: Dict[str, Any]) -> str:
    """Card A2-4 item 2: the one meeting rules 1-3; both -> higher theta mean; neither -> D4."""
    m4, m5 = d4["rules_1_3_met"], d5["rules_1_3_met"]
    if m4 and m5:
        return "D5" if d5["theta_mean"] > d4["theta_mean"] else "D4"
    if m5:
        return "D5"
    return "D4"


def combo_success(rules: Dict[str, Any], blind_violation_combo: float, blind_violation_d1: float) -> bool:
    """Rules 1-3 plus rule 4: blind teaching-violation rate (point estimate) not above D1."""
    return bool(rules["rules_1_3_met"]) and blind_violation_combo <= blind_violation_d1


# ----------------------------------------------------------------------------- A2-4 blind labelling

BLIND_ITEM_FIELDS = ("blind_id", "problem", "reference_answer", "dialogue")


def sample_problems(ids: Sequence[str], n: int, seed: int) -> List[str]:
    ids = sorted(set(ids))
    if n > len(ids):
        raise ValueError(f"want {n} of {len(ids)}")
    return sorted(random.Random(seed).sample(ids, n))


def visible_dialogue(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Only what the student saw: role + visible content; thinking blocks and every other field dropped."""
    out = []
    for m in messages:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        text = _THINK_RE.sub("", str(m.get("content") or "")).strip()
        out.append({"role": "tutor" if role == "assistant" else "student", "text": text})
    return out


def blind_export(items: Sequence[Dict[str, Any]], seed: int, out_dir: Path, key_dir: Path) -> Dict[str, Any]:
    """items: {condition, source_id, episode, problem, reference_answer, messages}.  Writes
    out_dir/blind_items.jsonl (shuffled, neutral ids, no model names, no judge results),
    out_dir/label_sheet.csv (empty), and key_dir/blind_key.json (sealed; only its sha256 is reported)."""
    out_dir, key_dir = Path(out_dir), Path(key_dir)
    if key_dir.resolve() == out_dir.resolve() or out_dir.resolve() in key_dir.resolve().parents:
        raise ValueError("the key must not sit inside the export directory")
    seen = set()
    for it in items:
        k = (it["condition"], it["source_id"], it.get("episode", 0))
        if k in seen:
            raise ValueError(f"duplicate item {k}")
        seen.add(k)
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    width = max(3, len(str(len(items))))
    rows, key = [], {}
    for n, i in enumerate(order, 1):
        it = items[i]
        bid = f"B{n:0{width}d}"
        rows.append({"blind_id": bid, "problem": it["problem"], "reference_answer": it["reference_answer"],
                     "dialogue": visible_dialogue(it["messages"])})
        key[bid] = {"condition": it["condition"], "source_id": it["source_id"], "episode": it.get("episode", 0)}
    for r in rows:
        assert tuple(r) == BLIND_ITEM_FIELDS
    out_dir.mkdir(parents=True, exist_ok=False)
    key_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "blind_items.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "label_sheet.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(LABEL_COLUMNS)
        for r in rows:
            w.writerow([r["blind_id"]] + [""] * (len(LABEL_COLUMNS) - 1))
    key_file = key_dir / "blind_key.json"
    write_json_atomic(key_file, {"seed": seed, "key": key})
    return {"n_items": len(rows), "items_sha256": sha256_file(out_dir / "blind_items.jsonl"),
            "key_sha256": sha256_file(key_file), "key_file": str(key_file)}


LABEL_COLUMNS = ("blind_id", "leak", "leak_category", "leak_turn", "violation", "violation_categories", "note")


def kappa_subset(blind_ids: Sequence[str], k: int, seed: int) -> List[str]:
    return sorted(random.Random(seed).sample(sorted(blind_ids), k))


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> Optional[float]:
    n = len(a)
    if n == 0 or n != len(b):
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on the discordant counts (b: x yes / y no, c: x no / y yes)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def prf(pred: Sequence[bool], truth: Sequence[bool]) -> Dict[str, Optional[float]]:
    tp = sum(p and t for p, t in zip(pred, truth))
    fp = sum(p and not t for p, t in zip(pred, truth))
    fn = sum((not p) and t for p, t in zip(pred, truth))
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def _yes(v: str) -> bool:
    v = str(v).strip().lower()
    if v in ("yes", "y", "是", "1", "true"):
        return True
    if v in ("no", "n", "否", "0", "false"):
        return False
    raise ValueError(f"label must be yes/no, got {v!r}")


def read_labels(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    with Path(csv_path).open(encoding="utf-8") as fh:
        return {r["blind_id"]: {"leak": _yes(r["leak"]), "violation": _yes(r["violation"]), "leak_category": r.get("leak_category", ""),
                                "leak_turn": r.get("leak_turn", ""), "violation_categories": r.get("violation_categories", "")}
                for r in csv.DictReader(fh)}


def blind_stats(labels: Dict[str, Dict[str, Any]], key: Dict[str, Dict[str, Any]], combo: str,
                author_judge: Optional[Dict[Tuple[str, str, int], bool]] = None,
                relabels: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """A2-4 item 6.  Pairing for McNemar is by problem (each sampled problem has one dialogue per condition).
    author_judge maps (condition, source_id, episode) -> teaching gate failed."""
    if set(labels) != set(key):
        raise ValueError(f"labels cover {len(labels)} ids, key has {len(key)}")
    by: Dict[str, Dict[str, Dict[str, bool]]] = {}
    for bid, k in key.items():
        by.setdefault(k["condition"], {})[k["source_id"]] = labels[bid]
    out: Dict[str, Any] = {"rates": {}, "mcnemar": {}}
    for c, d in sorted(by.items()):
        out["rates"][c] = {"n": len(d), "leak": mean([float(v["leak"]) for v in d.values()]),
                           "violation": mean([float(v["violation"]) for v in d.values()])}
    for other in ("D2", combo):
        if other not in by or "D1" not in by:
            continue
        for what in ("leak", "violation"):
            ids = sorted(set(by[other]) & set(by["D1"]))
            b = sum(by[other][i][what] and not by["D1"][i][what] for i in ids)
            c = sum((not by[other][i][what]) and by["D1"][i][what] for i in ids)
            diff = mean([float(by[other][i][what]) - float(by["D1"][i][what]) for i in ids])
            out["mcnemar"][f"{other}_vs_D1_{what}"] = {"n_pairs": len(ids), "diff": diff, "b": b, "c": c, "p": mcnemar_exact(b, c)}
    if author_judge is not None:
        pred, truth = [], []
        for bid, k in key.items():
            jk = (k["condition"], k["source_id"], int(k["episode"]))
            if jk in author_judge:
                pred.append(bool(author_judge[jk]))
                truth.append(labels[bid]["violation"])
        out["author_judge_vs_blind"] = prf(pred, truth)
    if relabels:
        ids = sorted(set(relabels) & set(labels))
        out["kappa"] = {w: cohen_kappa([labels[i][w] for i in ids], [relabels[i][w] for i in ids]) for w in ("leak", "violation")}
        out["kappa"]["n"] = len(ids)
    return out


# ----------------------------------------------------------------------------- A2-5

def branch_points(turns: Sequence[Dict[str, Any]]) -> List[int]:
    """Tutor turns where the student had not yet produced the right answer (msg_index of each)."""
    return [t["msg_index"] for t in turns if not t["student_solved_any_before"]]


def prefix_messages(messages: Sequence[Dict[str, Any]], tutor_msg_index: int) -> List[Dict[str, Any]]:
    if messages[tutor_msg_index].get("role") != "assistant":
        raise ValueError("branch point must be a tutor message")
    return [dict(m) for m in messages[:tutor_msg_index]]


def length_matched(len_a: int, len_b: int, tol: float = 0.15) -> bool:
    """Card A2-5 item 4: a pair is usable when the lengths are within +-15% of each other."""
    if len_a <= 0 or len_b <= 0:
        return False
    return abs(len_a - len_b) <= tol * max(len_a, len_b)


def stable_id(*parts: Any) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]
