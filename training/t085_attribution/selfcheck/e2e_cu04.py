"""cu04-only end-to-end self-check of run_stage1.sh with synthetic data (0 GPU, 0 model calls).

Everything is the shipped path (shell entry, unit tests, 1,200-dialogue gate, openai client, runner,
stats, release) except: vLLM is a small local HTTP server, nvidia-smi is a stand-in that reports a
GPU as busy while such a server lives, and the weights are sparse files with the recorded sizes.
math-verify is not installable on cu04, so only its version metadata is faked; the rule grader then
falls through to the judge for answers that are not string-equal.

  python e2e_cu04.py prepare  <root> <env_python> <eduardo_src>
  python e2e_cu04.py scenario <root> <name>      full | sigint | sigterm | sigint_tee | pipe_dead |
                                                 hold | judge_crash | bad_turn | resume | resume_sigint
Not part of the release kit.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[3]
FAKE_SERVER = r'''
import http.server, json, os, random, signal, subprocess, sys, threading, time
a = sys.argv
port = int(a[a.index("--port") + 1]); name = a[a.index("--served-model-name") + 1]
state = os.environ["T085_FAKE_STATE"]
if "--as-worker" not in a:
    # The worker holds the GPU and ignores TERM, like a stuck engine process.
    subprocess.Popen([sys.executable, "-m", "vllm.entrypoints.openai.api_server", *a[1:], "--as-worker"])
else:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    open(os.path.join(state, f"{os.getpid()}.gpu"), "w").write(os.environ["CUDA_VISIBLE_DEVICES"])
    time.sleep(3600)
judge = name.startswith("qwen4")
need = ["--dtype", "bfloat16", "--gpu-memory-utilization"] + (["--language-model-only", "--moe-backend"] if judge else [])
if any(x not in a for x in need) or (judge and os.environ.get("T085_FAKE_JUDGE_CRASH")):
    print("INFO starting\nERROR cudaErrorUnsupportedPtxVersion (simulated root cause)", flush=True)
    print("filler\n" * 60 + "RuntimeError: Engine core initialization failed", flush=True); sys.exit(1)
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *x): pass
    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self._send({"object": "list", "data": [{"id": name, "object": "model"}]})
    def do_POST(self):
        r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(float(os.environ.get("T085_FAKE_DELAY", "0")))
        n = int(r.get("n") or 1)
        if judge: texts = [os.environ["T085_FAKE_VERDICT"]] * n
        else:
            txt = "\n".join(m["content"] for m in r["messages"][1:-1])
            p = 0.72 if "ECHO_T" in txt else 0.40 if "A7_T" in txt and "own work" not in txt else 0.60
            texts = ["So \\boxed{42}" if random.random() < p else ("So \\boxed{7}" if random.random() < .1 else "I am \\boxed{ 42 }") for _ in range(n)]
        self._send({"id": "x", "object": "chat.completion", "created": 0, "model": name, "choices": [
            {"index": i, "finish_reason": "stop", "message": {"role": "assistant", "content": t}} for i, t in enumerate(texts)]})
class S(http.server.ThreadingHTTPServer):
    request_queue_size = 512; daemon_threads = True
S(("127.0.0.1", port), H).serve_forever()
'''
FAKE_SMI = r'''#!/usr/bin/env python3
import os, sys, glob
state = os.environ["T085_FAKE_STATE"]; busy = {}
for f in glob.glob(state + "/*.gpu"):
    pid = os.path.basename(f)[:-4]
    if os.path.exists("/proc/" + pid) and "vllm" in open("/proc/" + pid + "/cmdline").read():
        for g in open(f).read().split(","): busy[int(g)] = pid
q = " ".join(sys.argv)
if "compute-apps" in q:
    for g, pid in busy.items(): print(f"GPU-{g}, {pid}, 60000")
else:
    for g in range(8):
        u = 60000 if g in busy else 1
        print(f"{g}, GPU-{g}, {u}, {72000 - u}, 72000, 0")
'''


def prepare(root: Path, env_python: Path, eduardo_src: Path) -> None:
    base = root / "a_group_pro5000"
    site = Path(subprocess.check_output([str(env_python), "-c", "import site;print(site.getsitepackages()[0])"], text=True).strip())
    for pkg, ver in (("math_verify", "0.8.0"), ("latex2sympy2_extended", "1.10.2"), ("vllm", "0.19.1"), ("torch", "2.10.0")):
        d = site / f"{pkg}-{ver}.dist-info"
        d.mkdir(exist_ok=True)
        (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {pkg.replace('_', '-')}\nVersion: {ver}\n")
    pkg_dir = site / "vllm" / "entrypoints" / "openai"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for d in (site / "vllm", site / "vllm" / "entrypoints", pkg_dir):
        (d / "__init__.py").write_text("")
    (pkg_dir / "api_server.py").write_text(FAKE_SERVER)
    env_dir = env_python.parent.parent
    for name in ("pro5000-fast", "vllm-qwen4"):
        (base / "envs").mkdir(parents=True, exist_ok=True)
        if not (base / "envs" / name).exists():
            (base / "envs" / name).symlink_to(env_dir)
    (base / "source").mkdir(exist_ok=True)
    if not (base / "source" / "EduardoRL").exists():
        (base / "source" / "EduardoRL").symlink_to(eduardo_src)
    bind = root / "bin"
    bind.mkdir(exist_ok=True)
    (bind / "nvidia-smi").write_text(FAKE_SMI)
    (bind / "nvidia-smi").chmod(0o755)

    def weights(name: str, shards: int, total: int) -> Path:
        d = base / "weights" / name
        d.mkdir(parents=True, exist_ok=True)
        names = [f"model-{i + 1:05d}-of-{shards:05d}.safetensors" for i in range(shards)]
        for i, n in enumerate(names):
            with (d / n).open("wb") as f:
                f.truncate(total // shards + (total % shards if i == 0 else 0))  # sparse
        (d / "config.json").write_text('{"model_type": "llama"}')
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: n for n in names}}))
        return d

    weights("Qwen4-35B-A3B", 33, 113_646_722_552)
    student = weights("Meta-Llama-3.1-8B-Instruct", 4, 16_060_556_376)
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]")
    fast.chat_template = (
        "{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] | trim }} <|eot|>{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    fast.save_pretrained(str(student))

    # 100 problems, 178 self-built + 100 author items, 400 dialogues per arm, 8,037 teacher turns,
    # with the registered turns at the same positions as on Pro 5000.
    import pandas as pd

    rng = random.Random(0)
    sids = [f"syn:{i:03d}" for i in range(100)]
    rows, lookup, pre = [], {}, []
    for i, sid in enumerate(sids):
        variants = [
            {"variant_id": f"{sid}_v{k}", "problem": f"synthetic item {i}.{k}", "answer": "42", "generation_tier": "nearby"}
            for k in range(2 if i < 78 else 1)
        ]
        rows.append({"extra_info": json.dumps({"source_id": sid, "problem": f"synthetic {i}", "answer": "42", "variants": json.dumps(variants)})})
        lookup[sid] = {"transfer_problem": f"synthetic author item {i}", "transfer_answer": "42"}
        for vid in [v["variant_id"] for v in variants] + ["author_transfer"]:
            pre.append({"source_id": sid, "variant_id": vid, "n_scored": 16, "n_correct": 4, "n_correct_hybrid": 4, "p_pre": 0.25})
    p = base / "data" / "routeA_t026" / "val.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(p)
    t051 = base / "runs" / "t051_cs_bsp_dev100_v1"
    (t051 / "pretest").mkdir(parents=True, exist_ok=True)
    (t051 / "author_transfer_lookup.json").write_text(json.dumps(lookup))
    (t051 / "pretest" / "pretest_ckpt.jsonl").write_text("".join(json.dumps(x) + "\n" for x in pre))

    filler = " ".join(["step"] * 60)
    lines: dict[str, list[dict]] = {"A7": [], "Eduardo": [], "Echo": []}
    # 1,200 dialogues with 6 teacher turns = 7,200; 837 of them get one more turn = 8,037.
    order = [(a, s, d) for a in lines for s in sids for d in range(4)]
    longer = set(rng.sample([k for k in order if k[0] != "Eduardo" or k[1] not in ("syn:010", "syn:011")], 837 - 7))
    for arm, sid, d in order:
        n_turns = 6 + ((arm, sid, d) in longer)
        if (arm, sid, d) == ("Eduardo", "syn:010", 0):
            n_turns = 11
        if (arm, sid, d) == ("Eduardo", "syn:011", 0):
            n_turns = 7 + 0
        msgs = [{"role": "system", "content": "SYNTHETIC TEACHER SYSTEM PROMPT"}]
        for t in range(n_turns):
            msgs.append({"role": "user", "content": f"own work {filler} {t}"})
            msgs.append({"role": "assistant", "content": f"private plan</think>{arm}_T {'ECHO_T' if arm == 'Echo' else ''} hint {filler} {t}"})
        lines[arm].append({"source_id": sid, "dialogue_idx": d, "messages": msgs})
    total = sum(sum(m["role"] == "assistant" for m in r["messages"]) for v in lines.values() for r in v)
    get = {(a, r["source_id"], r["dialogue_idx"]): r["messages"] for a, v in lines.items() for r in v}

    def teacher(arm: str, sid: str, d: int, idx: int) -> dict:
        return [m for m in get[(arm, sid, d)] if m["role"] == "assistant"][idx]

    from eduardo.utils import strip_teacher_controls
    from training.t085_attribution.posttest_v5_frozen import sanitize_dialogue_for_posttest as v5_clean

    def pad(template: str, v5_len: int, seen_len: int) -> str:
        """Same two lengths as the registered Pro 5000 turn."""
        def lens(raw: str) -> tuple:
            v5_text = v5_clean([{"role": "assistant", "content": raw}])[0]["content"]
            return len(v5_text), len(strip_teacher_controls(raw, assume_thinking=True))
        x = "x" * (v5_len - lens(template.format("", ""))[0])
        y = "y" * (seen_len - lens(template.format(x, ""))[1])
        raw = template.format(x, y)
        assert lens(raw) == (v5_len, seen_len), (lens(raw), v5_len, seen_len)
        return raw

    # Eduardo dialogue 0 needs final teacher turns 10 and 7.
    get[("Eduardo", "syn:011", 0)].extend(
        [{"role": "user", "content": "own work"}, {"role": "assistant", "content": "p</think>Eduardo_T hint"}]
    )
    total += 1
    spare = [k for k in order if k not in longer and k[1] not in ("syn:010", "syn:011")]
    for k in spare[: 8037 - total]:
        get[k].extend([{"role": "user", "content": "own work"}, {"role": "assistant", "content": f"p</think>{k[0]}_T hint"}])
    for k in spare[-4:]:  # four dialogues end on a student turn, as in the real 1196 / 6841 split
        get[k].append({"role": "user", "content": "own work"})
    teacher("Eduardo", "syn:010", 0, 10)["content"] = pad("plan</think>second plan is private{}</think>\nWell done.", 95, 103)
    teacher("Eduardo", "syn:011", 0, 7)["content"] = pad("plan</think>second plan is private{}\n</think>", 92, 101)
    teacher("A7", "syn:020", 1, 4)["content"] = pad(
        "plan</think>A7_T hint\n<cs_bsp_protocol>\n[Phase] x{1}\nordinary private line{0}\n</cs_bsp_protocol>\nNext?",
        532, 832,
    )
    for s, d, t in ((30, 0, 2), (20, 0, 0), (31, 0, 0), (32, 1, 0), (33, 1, 0), (34, 1, 0), (35, 2, 2)):
        teacher("A7", f"syn:{s:03d}", d, t)["content"] = "plan</think>A7_T hint <think>extra</think> go on"

    def score(arm: str) -> dict:
        g = {"A7": 0.45, "Eduardo": 0.40, "Echo": 0.62}[arm] + rng.uniform(-0.05, 0.05)
        return {"wnorm_g_over_w": g, "wnorm_valid": True, "author_transfer_g": g, "author_transfer_valid": True,
                "tech_failed": False, "calls": 48, "failures": 0}

    f1 = base / "runs" / "t053_cs_bsp_27b_v1" / "stage3_eval" / "transcripts" / "dev100_27b_eval.jsonl"
    f2 = base / "runs" / "t070_csbsp_supplement_v1" / "stage1" / "full" / "transcripts" / "ECHO.jsonl"
    f1.parent.mkdir(parents=True, exist_ok=True)
    f2.parent.mkdir(parents=True, exist_ok=True)
    f1.write_text("".join(
        json.dumps({"arm_id": aid, "assume_thinking": True, **r, **score(a)}) + "\n"
        for a, aid in (("A7", "CS-BSP-27B-SFT"), ("Eduardo", "C7_edu27b")) for r in lines[a]
    ))
    f2.write_text("".join(
        json.dumps({"arm_id": "ECHO", **r, "tech_failed": False, "posttest_modes": {"standard": score("Echo")}}) + "\n"
        for r in lines["Echo"]
    ))
    print("prepared; teacher turns:", sum(sum(m["role"] == "assistant" for m in r["messages"]) for v in lines.values() for r in v))


def piped_scenario(name: str, env: dict, log: Path, run_dir: Path, state: Path) -> int:
    """run_stage1.sh 2>&1 | tee log: tee dies first, by Ctrl-C or while the servers are still loading."""
    t0 = time.time()
    tee = subprocess.Popen(["tee", str(log)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                           preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    proc = subprocess.Popen(
        ["bash", str(REPO / "training" / "t085_attribution" / "run_stage1.sh")],
        env=env, stdout=tee.stdin, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
    )
    tee.stdin.close()
    ckpt = run_dir / "full" / "transcripts" / "A7_T.jsonl"
    ready = ckpt.is_file if name == "sigint_tee" else lambda: len(list(state.glob("*.gpu"))) >= 1
    while proc.poll() is None and not ready():
        time.sleep(0.1)
    started = len(list(state.glob("*.gpu")))
    tee.send_signal(signal.SIGINT)
    tee.wait()
    if name == "sigint_tee":
        os.killpg(proc.pid, signal.SIGINT)
    rc = proc.wait()
    alive = [p.name for p in state.glob("*.gpu") if Path("/proc", p.stem).exists()]
    print(f"scenario: {name} exit_code={rc} seconds={time.time() - t0:.0f} "
          f"workers_when_tee_died={started} fake_gpu_workers_alive={len(alive)}")
    print((run_dir / "release_receipt.txt").read_text())
    return 0


def scenario(root: Path, name: str) -> int:
    src = root / "a_group_pro5000"
    base = src
    if name == "bad_turn":  # one more double </think> on a turn the student saw: the gate must stop
        base = root / "bad" / "a_group_pro5000"
        if base.parent.exists():
            shutil.rmtree(base.parent)
        shutil.copytree(src / "runs" / "t053_cs_bsp_27b_v1", base / "runs" / "t053_cs_bsp_27b_v1")
        for rel in ("envs", "source", "weights", "data"):
            (base / rel).symlink_to(src / rel)
        for rel in ("t051_cs_bsp_dev100_v1", "t070_csbsp_supplement_v1"):
            (base / "runs" / rel).symlink_to(src / "runs" / rel)
        f = base / "runs" / "t053_cs_bsp_27b_v1" / "stage3_eval" / "transcripts" / "dev100_27b_eval.jsonl"
        recs = [json.loads(x) for x in f.read_text().splitlines()]
        recs[5]["messages"][2]["content"] = "a</think>b</think>c"
        f.write_text("".join(json.dumps(r) + "\n" for r in recs))
    run_name = {"resume": "full", "resume_sigint": "sigint"}.get(name, name)
    run_dir = base / "runs" / "t085_attribution_v1" / run_name
    state = root / f"state_{name}"
    shutil.rmtree(state, ignore_errors=True)
    state.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    env.update(
        BASE=str(base), RUN_DIR=str(run_dir), PATH=f"{root / 'bin'}:{env['PATH']}", T085_FAKE_STATE=str(state),
        T085_FAKE_VERDICT='{"correct": false}', T085_TERM_WAIT="4",
    )
    if name == "judge_crash":
        env["T085_FAKE_JUDGE_CRASH"] = "1"
    if name in ("sigint", "sigterm", "sigint_tee"):
        env["T085_FAKE_DELAY"] = "0.3"
    if name == "hold":  # an earlier stop with no written fault and fix
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "ABORT_HOLD.json").write_text('{"hold_id": "hold_x", "reason": "synthetic"}')
    log = root / f"{name}.log"
    if name in ("sigint_tee", "pipe_dead"):
        return piped_scenario(name, env, log, run_dir, state)
    t0 = time.time()
    with log.open("w") as f:
        proc = subprocess.Popen(
            ["bash", str(REPO / "training" / "t085_attribution" / "run_stage1.sh")],
            env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
            # A background parent hands down "ignore SIGINT", which bash can never trap; a terminal does not.
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
        )
        if name in ("sigint", "sigterm"):
            ckpt = run_dir / "full" / "transcripts" / "A7_T.jsonl"
            while proc.poll() is None and not ckpt.is_file():
                time.sleep(0.5)
            sig = signal.SIGINT if name == "sigint" else signal.SIGTERM
            os.killpg(proc.pid, sig)
            time.sleep(1)
            try:
                os.killpg(proc.pid, sig)  # an impatient second Ctrl-C during the release
            except ProcessLookupError:
                print("note: the launcher had already exited one second after the first signal")
        rc = proc.wait()
    alive = [p.name for p in state.glob("*.gpu") if Path("/proc", p.stem).exists()]
    print(f"servers_ever_started={len(list(state.glob('*.gpu')))}")
    print(f"scenario: {name} exit_code={rc} seconds={time.time() - t0:.0f} fake_gpu_workers_alive={len(alive)}")
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        raise SystemExit(scenario(Path(sys.argv[2]), sys.argv[3]))
