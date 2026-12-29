"""Builds a throw-away Pro 5000 look-alike directory and runs the real launch command in it."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

from t074_dppo_probe.constants import DEFAULT_POOL_IDS_REL, DEFAULT_T023_MEASURED_REL, LAUNCH_APPROVAL_PHRASE
from t074_dppo_probe.tests.conftest import EDUARDORL_DIR, PKG_PARENT, STUBS

NVIDIA_SMI = """#!/bin/sh
# Fake: a GPU is in use exactly while the process that registered itself is alive.
total() { sum=0; for f in "$T074_FAKE_GPU_STATE"/$1.*; do [ -e "$f" ] || continue
  if kill -0 "${f##*.}" 2>/dev/null; then sum=$((sum + $(cat "$f"))); fi; done; echo $sum; }
case "$1" in
  --query-gpu=*) for g in 0 1 2 3 4 5 6 7; do echo "$g, $(total $g)"; done ;;
  --query-compute-apps=*) for f in "$T074_FAKE_GPU_STATE"/*.*; do [ -e "$f" ] || continue
    if kill -0 "${f##*.}" 2>/dev/null; then echo "GPU-x, ${f##*.}, $(cat "$f")"; fi; done ;;
  *) exit 2 ;;
esac
"""
QUOTA = """#!/bin/sh
echo "Disk quotas for user test (uid 1):"
echo "     Filesystem  blocks   quota   limit   grace   files   quota   limit   grace"
echo "/data 104857600 314572800 524288000 0 0 0"
"""


def _script(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def write_tiny_tokenizer(path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, **{f"w{i}": i for i in range(3, 256)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    fast.chat_template = "{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} {% endfor %}"
    fast.save_pretrained(path)
    (path / "config.json").write_text('{"model_type": "llama"}\n', encoding="ascii")


def write_synthetic_pool(base: Path, count: int = 12) -> None:
    """Made-up training rows with the real T-023 field names."""
    ids, measured = base / DEFAULT_POOL_IDS_REL, base / DEFAULT_T023_MEASURED_REL
    for p in (ids, measured):
        p.parent.mkdir(parents=True, exist_ok=True)
    ids.write_text("".join(json.dumps({"source_id": f"syn_{i:03d}"}) + "\n" for i in range(count)), encoding="utf-8")
    rows = [
        {"source_id": f"syn_{i:03d}", "source_problem": f"Compute {i} + 1.", "source_answer": str(i + 1),
         "llama8b_solve_rate": 0.25,
         "variants": [{"variant_id": "pt_a", "origin": "paper_transfer", "problem": f"Compute {i} + 2.",
                       "answer": str(i + 2), "n_scored": 16, "n_correct_hybrid": 4, "p_new": 0.25}]}
        for i in range(count)
    ]
    measured.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class LaunchBox:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.base, self.run_dir, self.state = root / "b", root / "r", root / "g"
        self.state.mkdir()
        self.a7, self.judge, self.student = (root / n for n in ("a7", "q4", "ll"))
        for d in (self.a7, self.judge, self.student):
            d.mkdir()
        write_tiny_tokenizer(self.a7)
        write_synthetic_pool(self.base)
        _script(root / "bin" / "nvidia-smi", NVIDIA_SMI)
        _script(root / "bin" / "quota", QUOTA)
        # Zero real GPUs: the wrapper hides them and keeps the requested ids only for the fake nvidia-smi.
        # The judge is started with an empty PYTHONPATH, as on the Pro 5000, so its wrapper adds the vllm stand-in.
        for name in ("pro5000-fast", "vllm-qwen4"):
            _script(self.base / "envs" / name / "bin" / "python",
                    f'#!/bin/sh\nexport T074_FAKE_CVD="$CUDA_VISIBLE_DEVICES" CUDA_VISIBLE_DEVICES=\nPYTHONPATH="${{PYTHONPATH:-{STUBS}}}" exec "{sys.executable}" "$@"\n')

    def env(self, scenario: str) -> dict[str, str]:
        import verl

        site = Path(verl.__file__).resolve().parent.parent
        return {
            **os.environ,
            "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": os.pathsep.join(map(str, (PKG_PARENT, STUBS, site))),
            "CUDA_VISIBLE_DEVICES": "",
            "T074_FAKE_GPU_STATE": str(self.state),
            "T074_TOY_CLUSTER": "1",
            "T074_TOY_SCENARIO": scenario,
        }

    def command(self, *extra: str, approval: str | None = LAUNCH_APPROVAL_PHRASE) -> list[str]:
        cmd = [
            sys.executable, "-B", "-m", "t074_dppo_probe.run_probe", "--base", str(self.base),
            "--a7-model", str(self.a7), "--judge-model", str(self.judge), "--student-model", str(self.student),
            "--eduardorl-dir", str(EDUARDORL_DIR), "--cpu-threads", "8", "--run-dir", str(self.run_dir), *extra,
        ]
        return cmd + (["--launch-approval", approval] if approval else [])

    def launch(self, scenario: str, *extra: str, timeout: float = 420, **kw) -> tuple[int, dict]:
        proc = subprocess.run(self.command(*extra, **kw), env=self.env(scenario), cwd=self.root, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        self.output = proc.stdout
        path = self.run_dir / "probe_summary.json"
        return proc.returncode, json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def tail(self) -> str:
        logs = sorted((self.run_dir / "logs").glob("*.log")) if self.run_dir.is_dir() else []
        return self.output[-3000:] + "".join(f"\n=== {p.name}\n{p.read_text(errors='replace')[-6000:]}" for p in logs)
