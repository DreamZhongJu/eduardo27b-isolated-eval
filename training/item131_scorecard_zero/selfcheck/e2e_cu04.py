"""Fake-env end-to-end harness for Item 131 Step 1 (cu04 ONLY; excluded from shipped zip).

Exercises:
  1. Synthetic full run (all 5 arms, 3 length rulers, cross-half >=75% split).
  2. Idempotent resume (--retry-failed-only skips 100% valid slots -> calls == 0).
  3. Damaged-slot resume (corrupts 1 slot in SFT.jsonl -> retries ONLY that 1 slot).
  4. Fake vLLM HTTP server (AsyncOpenAI n-merged client) + bash -n syntax check on run_step1.sh.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]


class _FakeVLLMHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path.startswith("/v1/models"):
            body = json.dumps({"data": [{"id": "fake"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        n = int(payload.get("n", 1))
        choices = [
            {
                "index": i,
                "message": {"role": "assistant", "content": " ".join(["work"] * 40) + " \\boxed{1}"},
                "finish_reason": "stop",
            }
            for i in range(n)
        ]
        body = json.dumps({"id": "fake-1", "choices": choices, "usage": {"completion_tokens": 45 * n}}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _extract_field(stdout: str, key: str) -> str:
    prefix = f"{key}: "
    for ln in reversed(stdout.splitlines()):
        if ln.startswith(prefix):
            return ln[len(prefix) :].strip()
    return ""


def _run_scenario(name: str) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT}/training/a_group_pro5000"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if name == "full_and_resume":
            run_dir = tmp / "run"
            cmd1 = [
                sys.executable, "-B", "-m", "training.item131_scorecard_zero.step1_runner",
                "--mode", "synthetic", "--run-dir", str(run_dir),
                "--synthetic-problems", "6", "--n-boot", "300",
            ]
            p1 = subprocess.run(cmd1, env=env, capture_output=True, text=True)
            if p1.returncode != 0:
                print(p1.stderr[-800:])
                return p1.returncode
            c1 = int(_extract_field(p1.stdout, "calls"))
            print(f"pass1: rc={p1.returncode} status={_extract_field(p1.stdout, 'status')} calls={c1} failures={_extract_field(p1.stdout, 'failures')}")
            assert c1 > 0, f"expected pass1 calls > 0, got {c1}"

            # 2) Idempotent resume: must make 0 new calls
            cmd2 = cmd1 + ["--retry-failed-only"]
            p2 = subprocess.run(cmd2, env=env, capture_output=True, text=True)
            if p2.returncode != 0:
                print(p2.stderr[-800:])
                return p2.returncode
            c2 = int(_extract_field(p2.stdout, "calls"))
            print(f"pass2_idempotent: rc={p2.returncode} status={_extract_field(p2.stdout, 'status')} calls={c2} failures={_extract_field(p2.stdout, 'failures')}")
            assert c2 == 0, f"expected idempotent resume calls == 0, got {c2}"

            # 3) Corrupt 1 slot in full/SFT.jsonl -> retry must re-run ONLY that 1 slot
            sft_ckpt = run_dir / "full" / "SFT.jsonl"
            lines = [ln for ln in sft_ckpt.read_text(encoding="utf-8").splitlines() if ln.strip()]
            first = json.loads(lines[0])
            first["tech_failed"] = True
            first["failures"] = 1
            lines[0] = json.dumps(first)
            sft_ckpt.write_text("\n".join(lines) + "\n", encoding="utf-8")

            p3 = subprocess.run(cmd2, env=env, capture_output=True, text=True)
            if p3.returncode != 0:
                print(p3.stderr[-800:])
                return p3.returncode
            c3 = int(_extract_field(p3.stdout, "calls"))
            sa3 = int(_extract_field(p3.stdout, "student_attempts"))
            print(f"pass3_repair_1_slot: rc={p3.returncode} status={_extract_field(p3.stdout, 'status')} calls={c3} student_attempts={sa3}")
            assert 0 < c3 < c1 // 10, f"expected partial repair 0 < {c3} < {c1 // 10}"
            return 0

        if name == "fake_http_and_bash":
            sh = REPO_ROOT / "training" / "item131_scorecard_zero" / "run_step1.sh"
            pb = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
            if pb.returncode != 0:
                print("bash -n failed:", pb.stderr)
                return pb.returncode
            print("bash_n: rc=0")

            srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeVLLMHandler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                script = (
                    "import asyncio, json, openai\n"
                    "from training.item131_scorecard_zero.truncation import call_student_batched_n_with_meta\n"
                    "async def main():\n"
                    f"    c = openai.AsyncOpenAI(base_url='http://127.0.0.1:{port}/v1', api_key='EMPTY', timeout=30, max_retries=0)\n"
                    "    r = await call_student_batched_n_with_meta(c, model='fake', messages=[{'role':'user','content':'q'}], total_k=16, chunk_n=8)\n"
                    "    print(json.dumps({'ok': r['failed_attempts']==0 and len(r['choices'])==16, 'http_reqs': r['http_requests']}))\n"
                    "asyncio.run(main())\n"
                )
                po = subprocess.run([sys.executable, "-B", "-c", script], env=env, capture_output=True, text=True)
                print("fake_http_stdout:", po.stdout.strip())
                if po.returncode != 0:
                    print("fake_http_stderr:", po.stderr[-800:])
                    return po.returncode
                assert json.loads(po.stdout.strip())["ok"] is True
            finally:
                srv.shutdown()
            return 0

        raise ValueError(f"Unknown scenario: {name}")


if __name__ == "__main__":
    scenario = sys.argv[1] if len(sys.argv) > 1 else "full_and_resume"
    raise SystemExit(_run_scenario(scenario))
