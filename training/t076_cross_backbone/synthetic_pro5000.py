"""Synthetic Pro 5000 tree + loopback fake model services for T-076 tests (no real data, no GPU, no model).

`build_tree()` writes a base directory that satisfies the REAL locked constants of this package (byte sizes,
shard names, 278 pretest keys, T-051 report numbers) with made-up arithmetic problems. Weight shards are sparse
files. `FakeServices` answers the OpenAI-compatible endpoints the live runner uses, on 127.0.0.1 only.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Callable, Iterator, Optional
import uuid

from training.t070_csbsp_supplement.live_rollout import LOCKED_QWEN4_SHARD_COUNT, LOCKED_QWEN4_TOTAL_SHARD_BYTES
from training.t076_cross_backbone.arm_configs import (
    MODEL_LOCK_SPECS,
    T076_BASE_ENV_NAME,
    T076_L2S_SITE_PARTS,
    build_all_t076_arm_specs,
)
from training.t076_cross_backbone.pretest_evidence import FROZEN_VAL_BYTES, PRETEST_CKPT_BYTES
from training.t076_cross_backbone.weight_locks import XHIGH_REASONING_PREFIX, dev100_data_paths

LEGACY_V1_FILE_COUNT = 14

# Renders exactly like the locked Qwen3.8 / Eduardo templates for the message shapes used here.
SYNTHETIC_TEMPLATE = (
    "{%- for m in messages %}"
    "{%- if m.role == 'system' %}{{- '<|im_start|>system\\n' + (('" + XHIGH_REASONING_PREFIX + "' + '\\n\\n')"
    " if enable_thinking else '') + m.content + '<|im_end|>\\n' }}"
    "{%- elif m.role == 'assistant' %}{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' + m.content + '<|im_end|>\\n' }}"
    "{%- else %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n' }}{%- endif %}"
)


def _write_padded(path: Path, text: str, size: int, pad: str = " ") -> None:
    raw = text.encode("utf-8")
    if len(raw) > size:
        raise ValueError(f"synthetic {path.name} is {len(raw)} bytes, over the locked {size}")
    path.write_bytes(raw + pad.encode() * (size - len(raw)))


def _byte_level_vocab() -> dict[str, int]:
    """GPT-2 byte alphabet (256 single-byte tokens) plus the three locked special-token ids."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    chars = {b: chr(b) for b in keep}
    extra = 0
    for b in range(256):
        if b not in chars:
            chars[b] = chr(256 + extra)
            extra += 1
    vocab = {chars[b]: b for b in range(256)}
    vocab.update({"<|endoftext|>": 248044, "<|im_start|>": 248045, "<|im_end|>": 248046})
    return vocab


def _tokenizer_json() -> str:
    vocab = _byte_level_vocab()
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    return json.dumps(
        {
            "version": "1.0", "truncation": None, "padding": None,
            "added_tokens": [
                {"id": vocab[t], "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                 "normalized": False, "special": True}
                for t in ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
            ],
            "normalizer": None, "pre_tokenizer": byte_level, "post_processor": None, "decoder": byte_level,
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                      "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "vocab": vocab, "merges": []},
        }
    )


def write_model_dir(model_key: str, wdir: Path) -> Path:
    """One locked model directory: real shard names and sizes (sparse), exact metadata byte sizes."""
    lock = MODEL_LOCK_SPECS[model_key]
    wdir.mkdir(parents=True)
    for name, info in lock["shards"].items():
        with (wdir / name).open("wb") as f:
            f.truncate(int(info["bytes"]))
    shards = sorted(lock["shards"])
    count = lock.get("index_weight_count", 200)
    text_cfg = {
        "dtype": "bfloat16",
        **{k: lock[k] for k in ("max_position_embeddings", "num_hidden_layers", "hidden_size", "vocab_size")},
    }
    cfg: dict[str, Any] = {"architectures": lock["architectures"], "model_type": lock["model_type"]}
    cfg.update(text_cfg if model_key == "student_llama8b" else {"text_config": text_cfg})
    tok_cfg = {k: lock[k] for k in ("tokenizer_class", "eos_token", "pad_token", "bos_token", "model_max_length") if k in lock}
    contents = {
        "config.json": json.dumps(cfg),
        "generation_config.json": json.dumps({"eos_token_id": lock.get("eos_token_id", 1)}),
        "tokenizer_config.json": json.dumps(tok_cfg),
        "tokenizer.json": _tokenizer_json(),
        "vocab.json": json.dumps(_byte_level_vocab()),
        "merges.txt": "#version: 0.2\n",
        "model.safetensors.index.json": json.dumps(
            {"metadata": {"total_size": float(lock.get("index_total_size", 1))},
             "weight_map": {f"w{i}": shards[i % len(shards)] for i in range(count)}}
        ),
    }
    for name, size in lock["meta_bytes"].items():
        if name == "chat_template.jinja":
            _write_padded(wdir / name, SYNTHETIC_TEMPLATE + "{#", size - 2, "x")
            with (wdir / name).open("ab") as f:
                f.write(b"#}")
        else:
            _write_padded(wdir / name, contents[name], size)
    return wdir


def write_hf_download_records(model_key: str, wdir: Path, *, revision: Optional[str] = None) -> None:
    lock = MODEL_LOCK_SPECS[model_key]
    d = wdir / ".cache" / "huggingface" / "download"
    d.mkdir(parents=True, exist_ok=True)
    for name, info in lock["shards"].items():
        (d / f"{name}.metadata").write_text(
            f"{revision or lock['revision']}\n{info.get('lfs_sha256', '')}\n1.0\n", encoding="utf-8"
        )


def _write_qwen4_dir(qdir: Path) -> None:
    qdir.mkdir(parents=True)
    n = LOCKED_QWEN4_SHARD_COUNT
    names = [f"model-{i:05d}-of-{n:05d}.safetensors" for i in range(1, n + 1)]
    each = LOCKED_QWEN4_TOTAL_SHARD_BYTES // n
    for i, name in enumerate(names):
        with (qdir / name).open("wb") as f:
            f.truncate(each + (LOCKED_QWEN4_TOTAL_SHARD_BYTES - each * n if i == 0 else 0))
    (qdir / "config.json").write_text("{}", encoding="utf-8")
    (qdir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {f"w{i}": s for i, s in enumerate(names)}}), encoding="utf-8"
    )


def _question(kind: str, a: int, b: int) -> tuple[str, str]:
    return f"{kind}: compute {a} + {b}.", str(a + b)


def write_dev100(base: Path) -> None:
    """100 made-up problems whose pretest reproduces the T-051 report numbers."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    paths = dev100_data_paths(base)
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    sids = [f"syn{i:03d}" for i in range(100)]
    # 178 variants: 53 easy, 50 moderate, 75 hard; correct answers sum to 1,119. Author: 100, sum 468.
    new_sb = [14] * 53 + [6] * 50 + [2] * 2 + [1] * 73
    new_au = [5] * 68 + [4] * 32
    slots = [(i, 0) for i in range(100)] + [(i, 1) for i in range(78)]
    rows: list[dict[str, Any]] = []
    recs: list[dict[str, Any]] = []
    same_left = 48
    variants: dict[int, list[dict[str, Any]]] = {i: [] for i in range(100)}
    for k, (i, j) in enumerate(slots):
        n = new_sb[k]
        if j == 0 and i < 46:
            old = 12  # makes exactly the first 46 problems "hard46"
        elif same_left:
            old, same_left = n, same_left - 1
        else:
            old = n + 1
        q, ans = _question(f"Variant {j} of {sids[i]}", 100 + i, 10 + j)
        vid = f"{sids[i]}_v{j}"
        variants[i].append(
            {"variant_id": vid, "problem": q, "answer": ans, "n_correct_hybrid": old, "p_pre": old / 16,
             "generation_tier": "nearby", "origin": "synthetic"}
        )
        recs.append({"source_id": sids[i], "variant_id": vid, "line": "selfbuilt", "tier": "nearby", "n": n, "old": old / 16})
    author: dict[str, dict[str, Any]] = {}
    for i, sid in enumerate(sids):
        n = new_au[i]
        old_p = (n if i < 31 else n + 1) / 16
        q, ans = _question(f"Transfer of {sid}", 300 + i, 7)
        author[sid] = {"transfer_problem": q, "transfer_answer": ans, "pre_solve_rate_transfer_problem": old_p}
        recs.append({"source_id": sid, "variant_id": "author_transfer", "line": "author", "tier": "author", "n": n, "old": old_p})
        q0, a0 = _question(f"Original {sid}", 500 + i, 3)
        rows.append({"source_id": sid, "problem": q0, "answer": a0, "variants": json.dumps(variants[i])})
    assert sum(new_sb) == 1119 and sum(new_au) == 468

    paths["author_lookup"].write_text(json.dumps(author), encoding="utf-8")
    paths["source_pretest_jsonl"].write_text(
        "".join(json.dumps({"source_id": s, "n_scored": 16, "n_correct_hybrid": 4 if i < 46 else 12}) + "\n"
                for i, s in enumerate(sids)), encoding="utf-8")
    paths["t023_jsonl"].write_text(
        "".join(json.dumps({"source_id": s, "variants": [{**v, "n_scored": 16} for v in variants[i]]}) + "\n"
                for i, s in enumerate(sids)), encoding="utf-8")

    def write_val(pad: int) -> int:
        table = pa.table({"extra_info": rows, "pad": ["x" * pad] + [""] * 99})
        pq.write_table(table, paths["val_parquet"], compression="none", use_dictionary=False, write_statistics=False)
        return paths["val_parquet"].stat().st_size

    pad = 1000
    for _ in range(6):
        size = write_val(pad)
        if size == FROZEN_VAL_BYTES:
            break
        pad += FROZEN_VAL_BYTES - size
    assert size == FROZEN_VAL_BYTES, size

    items_dir = paths["pretest_ckpt"].parent / "items"
    items_dir.mkdir()
    lines: list[str] = []
    llm_left = 2936
    for r in recs:
        n = r["n"]
        p_tilde = (n + 0.5) / 17.0
        b = math.log((1.0 - p_tilde) / p_tilde)
        common = {
            "source_id": r["source_id"], "variant_id": r["variant_id"], "line": r["line"], "tier": r["tier"],
            "k_samples": 16, "n_scored": 16, "n_correct": n, "n_correct_hybrid": n, "p_pre": n / 16,
            "old_p_pre": r["old"], "b": b, "w": 1.0 + max(0.0, b),
        }
        llm = min(16, llm_left)
        llm_left -= llm
        lines.append(json.dumps({**common, "old_n_correct": round(r["old"] * 16), "student_calls": 16, "student_failed": 0,
                                 "grader_llm_calls": llm, "grader_llm_unknown": 0, "grader_tech_failed": 0},
                                separators=(",", ":")))
        name = hashlib.sha256(f"{r['source_id']}|{r['variant_id']}".encode()).hexdigest()[:24]
        (items_dir / f"{name}.json").write_text(json.dumps({**common, "responses": [
            {"idx": k, "text": "synthetic", "status": "correct" if k < n else "incorrect", "correct": int(k < n)}
            for k in range(16)]}), encoding="utf-8")
    assert llm_left == 0
    body = "\n".join(lines)
    _write_padded(paths["pretest_ckpt"], body, PRETEST_CKPT_BYTES - 1)
    with paths["pretest_ckpt"].open("ab") as f:
        f.write(b"\n")


def write_grading_sites(base: Path, vendor_math: Path, mpmath_dir: Path) -> tuple[Path, Path]:
    """Real vendored grading packages in a fake `pro5000-fast` env; fake latex2sympy2 1.5.4 in the v1 site.

    The two origin-checked packages are copied; their plain dependencies are only linked (read-only use).
    """
    env = base / "envs" / T076_BASE_ENV_NAME
    site = env / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True)
    for src in [*vendor_math.iterdir(), mpmath_dir]:
        if src.name.startswith(("math_verify", "latex2sympy2_extended")):
            shutil.copytree(src, site / src.name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            (site / src.name).symlink_to(src)
    iso = base.joinpath("runs", *T076_L2S_SITE_PARTS)
    write_fake_dist(iso, "latex2sympy2", "latex2sympy2", "1.5.4")
    return env, iso


def write_fake_dist(site: Path, dist: str, module: str, version: str) -> None:
    site.mkdir(parents=True, exist_ok=True)
    (site / f"{module}.py").write_text("SYNTHETIC = True\n", encoding="utf-8")
    info = site / f"{dist.replace('-', '_')}-{version}.dist-info"
    info.mkdir(exist_ok=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n", encoding="utf-8")


def build_tree(
    base: Path, *, vendor_math: Optional[Path] = None, mpmath_dir: Optional[Path] = None
) -> dict[str, Path]:
    """Full synthetic base. Without `vendor_math` and `mpmath_dir` the grading-package sites are left out."""
    base.mkdir(parents=True, exist_ok=True)
    out = {
        "base": base,
        "qwen38": write_model_dir("qwen38_27b", base / "weights" / "Qwen3.8-27B"),
        "eduardo": write_model_dir("eduardo_27b", base / "weights" / "Eduardo-27b-3bbf17e"),
        "student": write_model_dir("student_llama8b", base / "weights" / "Meta-Llama-3.1-8B-Instruct"),
        "qwen4": base / "weights" / "Qwen4-35B-A3B",
        "legacy": base / "runs" / "t076_cross_backbone_v1",
    }
    _write_qwen4_dir(out["qwen4"])
    write_dev100(base)
    if vendor_math is not None and mpmath_dir is not None:
        out["env"], out["iso"] = write_grading_sites(base, vendor_math, mpmath_dir)
    legacy = out["legacy"] / "stage1_smoke"
    legacy.mkdir(parents=True)
    for i in range(LEGACY_V1_FILE_COUNT):
        (legacy / f"kept_{i:02d}.txt").write_text(f"kept file {i}\n", encoding="utf-8")
    return out


# --- fake services -----------------------------------------------------------------------------------------

_SUM_RE = re.compile(r"compute (\d+) \+ (\d+)")
_STATUS = (
    "[Spine] 1) read -> 2) add -> 3) check\n"
    "[State] turn={t}/10 | step={t}/3 | diag=NO_ATTEMPT | conf=VERIFIED\n"
    "[Phase] PHASE_1_ALIGN\n[Plan] give hint {t}\n"
)
TUTORS = ("tutor-qwen38-27b", "tutor-eduardo-27b")
STUDENT = "student-8b"
JUDGE = "qwen4-35b-a3b"

# fault(role, info) -> None (answer normally) | ("status", code) | ("text", replacement)
Fault = Callable[[str, dict[str, Any]], Optional[tuple[str, Any]]]


class FakeServices:
    """Four loopback servers (2 tutors, 1 student, 1 judge) with call counters and injectable faults."""

    def __init__(self, fault: Optional[Fault] = None, tutor_delay_s: float = 0.0) -> None:
        self.fault = fault or (lambda role, info: None)
        self.tutor_delay_s = tutor_delay_s
        self.lock = threading.Lock()
        self.model_calls: Counter[str] = Counter()
        self.student_payloads: list[str] = []
        self._servers: dict[str, ThreadingHTTPServer] = {}
        self._threads: list[threading.Thread] = []
        specs = build_all_t076_arm_specs()
        # Longest template first: C1's prompt is a prefix of the C2/C3 prompts
        self._qwen_arms = sorted(
            ((a, [x.strip() for x in specs[a].system_prompt_template.split("{problem}")]) for a in ("C1", "C2", "C3")),
            key=lambda x: -sum(map(len, x[1])),
        )

    def url(self, served: str) -> str:
        return f"http://127.0.0.1:{self._servers[served].server_address[1]}/v1"

    def ports(self) -> list[int]:
        return [s.server_address[1] for s in self._servers.values()]

    def __enter__(self) -> "FakeServices":
        for served in (*TUTORS, STUDENT, JUDGE):
            srv = ThreadingHTTPServer(("127.0.0.1", 0), self._handler(served))
            srv.daemon_threads = True
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            t.start()
            self._servers[served] = srv
            self._threads.append(t)
        return self

    def __exit__(self, *_exc: Any) -> None:
        for s in self._servers.values():
            s.shutdown()
            s.server_close()
        for t in self._threads:
            t.join(5)

    def _handler(outer, served: str) -> type:
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a: Any) -> None:
                pass

            def _send(self, code: int, obj: Any) -> None:
                raw = json.dumps(obj).encode()
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True

            def do_GET(self) -> None:
                self._send(200, {"object": "list", "data": [{"id": served, "object": "model"}]})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self._send(*outer._answer(served, body))

        return Handler

    def _answer(self, served: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        n = int(body.get("n") or 1)
        if served in TUTORS:
            prompt = body["prompt"]
            arm = "A4" if served == TUTORS[1] else next(a for a, parts in self._qwen_arms if all(p in prompt for p in parts))
            turn = prompt.count("<|im_start|>assistant\n")
            info: dict[str, Any] = {"arm": arm, "turn": turn, "prompt": prompt}
            role = "tutor"
        elif served == STUDENT:
            text = json.dumps(body["messages"], ensure_ascii=False)
            role = "posttest" if n > 1 or not any(m["role"] == "system" for m in body["messages"]) else "classroom"
            info = {"messages": body["messages"], "text": text, "n": n}
        else:
            role, info = "judge", json.loads(body["messages"][1]["content"])
        with self.lock:
            self.model_calls[role] += 1
            if served == STUDENT:
                self.student_payloads.append(text)
            fault = self.fault(role, info)
        if fault and fault[0] == "status":
            return fault[1], {"error": {"message": "synthetic failure", "type": "server_error"}}
        if role == "tutor":
            time.sleep(self.tutor_delay_s)
            visible = "Well done. <end_of_conversation>" if turn >= 3 else f"Hint {turn}: add the two numbers."
            out = fault[1] if fault else f"plan step {turn}\n{_STATUS.format(t=turn)}</think>\n\n{visible}"
            choices = [{"index": 0, "text": out, "finish_reason": "stop", "logprobs": None}]
            obj = "text_completion"
        else:
            choices = [
                {"index": i, "finish_reason": "stop", "message": {"role": "assistant", "content": c}}
                for i, c in enumerate([fault[1]] * n if fault else self._chat(role, info, n))
            ]
            obj = "chat.completion"
        usage = {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}
        return 200, {"id": uuid.uuid4().hex, "object": obj, "created": 0, "model": served, "choices": choices, "usage": usage}

    @staticmethod
    def _chat(role: str, info: dict[str, Any], n: int) -> list[str]:
        if role == "judge":
            # Right number in words but no box: the rule grader fails, the judge says yes
            said = re.search(r"total is (\d+)", info["student_response"])
            return [json.dumps({"correct": bool(said and said.group(1) == info["reference_answer"])})]
        tag = uuid.uuid4().hex[:8]
        if role == "classroom":
            a, b = map(int, _SUM_RE.findall(info["text"])[0])
            replies = sum(m["role"] == "assistant" for m in info["messages"])
            if replies >= 2:
                return [f"So the answer is \\boxed{{{a + b}}}. (ref {tag})"]
            return [f"Maybe the total is {a + b + 1}. (ref {tag})"]
        a, b = map(int, _SUM_RE.findall(info["messages"][-1]["content"])[-1])
        # Cycle: boxed right (rule), unboxed right (judge yes), unboxed wrong (judge no)
        forms = (f"\\boxed{{{a + b}}}", f"The total is {a + b}.", f"The total is {a + b + 1}.")
        return [f"{forms[i % 3]} (ref {tag}-{i})" for i in range(n)]


@contextmanager
def replaced_file(path: Path, content: Optional[bytes]) -> Iterator[None]:
    """Temporarily replace (or remove, with None) one synthetic input file."""
    old = path.read_bytes()
    try:
        path.unlink() if content is None else path.write_bytes(content)
        yield
    finally:
        path.write_bytes(old)
