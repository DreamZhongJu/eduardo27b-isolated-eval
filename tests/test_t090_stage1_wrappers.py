"""Auditable fake-environment regression tests for T-090 Stage 1 wrapper scripts.

Covers all 14+ wrapper gates plus explicit same-env logging/assertions proving that
``vllm.entrypoints.openai.api_server --help``, ``curl --version``, and ``nvidia-smi -L``
ALL execute under the EXACT same ``LD_LIBRARY_PATH``, ``PYTHONPATH``, and
``CUDA_VISIBLE_DEVICES=""`` environment before GPU allocation.

Pure CPU / synthetic fixtures; does not touch Pro 5000, A100, or any real data.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_ORIG = "/data/users/zhujie/bzhang/a_group_pro5000"
PINNED_CORE_COMMIT = "e4bb3b4e05ed8020d98c371b4a54e9936aba9c4d"
S_FIRST = REPO_ROOT / "scripts" / "run_t090_stage1_start_e4bb.sh"
S_RESUME = REPO_ROOT / "scripts" / "run_t090_stage1_resume_e4bb.sh"
REAL_QUOTA_OK = (
    "Disk quotas for user zhujie (uid 1000):\n"
    "     Filesystem   space   quota   limit   grace\n"
    "   /dev/nvme1n1    294G    300G    500G           2002k       0       0"
)


def _baseline_prep_summary() -> dict:
    return {
        "selection": {
            "t053_seg_ge2_problems": 505,
            "t053_turn_clean_candidate_problems": 504,
            "t053_turn_failed_problems_count": 1,
            "candidate_orig_collision_stats": {
                # Deliberately omit zero-count keys to match collections.Counter() JSON
                "dropped_union_all_total": 24,
                "dropped_union_author_total": 21,
                "dropped_union_self_total": 3,
                "hit_own_all_total": 24,
            },
            "problems_emptied_by_collision_drop": 0,
            "backfilled_vs_old_sample_count": 1,
            "half_a_problems": 100,
            "half_b_problems": 100,
            "post_split_check": {
                "ok": True,
                "orig_vs_orig_cross_half": 0,
                "hw_vs_all_selected_orig": 0,
                "min_hw_per_problem": 1,
            },
            "hw_total": 358,
            "hw_self_total": 197,
            "hw_author_total": 161,
            "hw_by_half": {
                "A": {"self_built": 98, "author": 80, "probs_with_self": 98, "probs_with_author": 80},
                "B": {"self_built": 99, "author": 81, "probs_with_self": 99, "probs_with_author": 81},
            },
            "orig_total": 200,
            "orig_pre_ge90": 7,
            "hw_pre_ge90_total": 28,
            "hw_pre_ge90_self": 21,
            "hw_pre_ge90_author": 7,
            "official_exam_calls_7models_k16": 62496,
        },
        "train_half_A": {
            "n_examples": 200,
            "n_unique_problems": 100,
            "token_length_stats": {"checked": True, "over_max_seq_len": 0, "max": 3366},
        },
        "train_half_B": {
            "n_examples": 200,
            "n_unique_problems": 100,
            "token_length_stats": {"checked": True, "over_max_seq_len": 0, "max": 3341},
        },
        "binding_path": "/old/path/run_binding.json",
    }


def _make_fake_tar(
    dst: Path,
    *,
    run_stage1_exit0_no_done: bool = False,
    resume_add_fails: int = 1,
    resume_add_calls: int = 32,
) -> None:
    with tempfile.TemporaryDirectory() as td:
        ex = Path(td) / f"eduardo27b-isolated-eval-{PINNED_CORE_COMMIT}"
        (ex / "scripts").mkdir(parents=True)
        (ex / "t090_closed_book").mkdir(parents=True)
        (ex / "t090_closed_book" / "stage1_runner.py").write_text("# stub\n", encoding="utf-8")
        log_var = "${T090_RUN_DIR:-<DEFAULT>}"
        if run_stage1_exit0_no_done:
            rs_body = f"""#!/usr/bin/env bash
echo "RUN_STAGE1_CWD=$(pwd) T090_RUN_DIR={log_var} LD_LIB=${{LD_LIBRARY_PATH:-<UNSET>}} ARG1=$1"
echo "T090_ENV_KEYS=$(env | grep '^T090_' | sort | tr '\\n' ',')"
echo "PRO5000_ENV_KEYS=$(env | grep '^PRO5000_' | sort | tr '\\n' ',')"
echo "ABORTED_EARLY_WITHOUT_DONE"
exit 0
"""
        else:
            rs_body = f"""#!/usr/bin/env bash
echo "RUN_STAGE1_CWD=$(pwd) T090_RUN_DIR={log_var} LD_LIB=${{LD_LIBRARY_PATH:-<UNSET>}} ARG1=$1"
echo "T090_ENV_KEYS=$(env | grep '^T090_' | sort | tr '\\n' ',')"
echo "PRO5000_ENV_KEYS=$(env | grep '^PRO5000_' | sort | tr '\\n' ',')"
if [ -n "${{T090_RUN_DIR:-}}" ] && [ -f "${{T090_RUN_DIR}}/exam/exam_attempts_ledger.jsonl" ]; then
  printf '{{"n_attempts": {resume_add_calls}, "n_failed": {resume_add_fails}}}\\n' >> "${{T090_RUN_DIR}}/exam/exam_attempts_ledger.jsonl"
fi
echo "status: T090_SMOKE_VERIFY_OK"
echo "status: T090_STAGE1_DONE"
echo "rc: 0"
exit 0
"""
        rs = ex / "scripts" / "run_stage1.sh"
        rs.write_text(rs_body, encoding="utf-8")
        rs.chmod(0o755)
        subprocess.run(["tar", "-czf", str(dst), "-C", td, ex.name], check=True)


def _make_fake_env(
    root: Path,
    *,
    quota_out: str = REAL_QUOTA_OK,
    tar_p: Path,
    n_free_gpus: int = 6,
    vllm_help_fail: bool = False,
    curl_version_fail: bool = False,
    nvsmi_list_fail: bool = False,
    prep_mismatch: bool = False,
    shared_prob: bool = False,
    grader_always_zero: bool = False,
    old_v2_run: bool = False,
    old_calls: int = 62496,
    old_fails: int = 5,
    old_bad_adapter: bool = False,
    old_completed: bool = False,
) -> tuple:
    bin_dir = root / "bin"
    b = root / "pro5000"
    env_dir = b / "envs/pro5000-fast"
    qenv = b / "envs/vllm-qwen4"
    edu = b / "source/EduardoRL"
    rd_v1 = b / "runs/t090_closed_book_v1"
    rd_v2 = b / "runs/t090_closed_book_v2"
    env_trace = root / "env_trace.jsonl"
    for d in (
        bin_dir,
        env_dir / "bin",
        env_dir / "lib",
        qenv,
        edu / "eduardo/configs/prompts",
        rd_v1 / "deps_l2s154/site",
        rd_v1 / "prepared",
        rd_v1 / "adapters/student-ep1-A",
    ):
        d.mkdir(parents=True, exist_ok=True)
    (edu / "eduardo/configs/prompts/student_prompt.txt").write_text("You are a student.\n", encoding="utf-8")
    (rd_v1 / "prepared/prep_summary.json").write_text(json.dumps(_baseline_prep_summary(), indent=2) + "\n", encoding="utf-8")
    (rd_v1 / "deps_l2s154/site/latex2sympy2.py").write_text("# isolated 1.5.4\n", encoding="utf-8")
    (rd_v1 / "adapters/student-ep1-A/OLD_MARKER").write_text("do_not_copy\n", encoding="utf-8")

    if old_v2_run:
        for d in (rd_v2 / "deps_l2s154/site", rd_v2 / "prepared", rd_v2 / "exam"):
            d.mkdir(parents=True, exist_ok=True)
        (rd_v2 / "prepared/prep_summary.json").write_text(json.dumps(_baseline_prep_summary(), indent=2) + "\n", encoding="utf-8")
        (rd_v2 / "prepared/run_binding.json").write_text("{}\n", encoding="utf-8")
        (rd_v2 / "deps_l2s154/site/latex2sympy2.py").write_text("# isolated 1.5.4\n", encoding="utf-8")
        (rd_v2 / "exam/exam_run_manifest.json").write_text("{}\n", encoding="utf-8")
        (rd_v2 / "exam/exam_records.jsonl").write_text("{}\n", encoding="utf-8")
        (rd_v2 / "exam/exam_attempts_ledger.jsonl").write_text(
            json.dumps({"n_attempts": old_calls, "n_failed": old_fails}) + "\n", encoding="utf-8"
        )
        for ep in (1, 4, 16):
            for h in ("A", "B"):
                ad = rd_v2 / "adapters" / f"student-ep{ep}-{h}"
                ad.mkdir(parents=True, exist_ok=True)
                (ad / "adapter_model.safetensors").write_bytes(b"1234")
                (ad / "adapter_config.json").write_text("{}\n", encoding="utf-8")
                dec = False if (old_bad_adapter and ep == 4 and h == "B") else True
                (ad / "adapter_manifest.json").write_text(json.dumps({"loss_decreased": dec}) + "\n", encoding="utf-8")
        if old_completed:
            (rd_v2 / "summary").mkdir(parents=True, exist_ok=True)
            (rd_v2 / "summary/t090_stage1_summary.json").write_text("{}\n", encoding="utf-8")

    # Fake quota
    (bin_dir / "quota").write_text(f"#!/usr/bin/env bash\ncat <<'EOF'\n{quota_out}\nEOF\nexit 0\n", encoding="utf-8")
    (bin_dir / "quota").chmod(0o755)

    # Helper to append exact env snapshot to env_trace.jsonl
    rec_py = (
        f"import json,os,sys; "
        f"open({str(env_trace)!r},'a',encoding='utf-8').write(json.dumps({{"
        f"'cmd':sys.argv[1],'args':sys.argv[2:],'CVD':os.environ.get('CUDA_VISIBLE_DEVICES'),"
        f"'LD':os.environ.get('LD_LIBRARY_PATH'),'PP':os.environ.get('PYTHONPATH')}})+'\\n')"
    )

    # Fake curl (logs env on --version)
    curl_ver = "exit 9" if curl_version_fail else "echo 'curl 8.0'; exit 0"
    (bin_dir / "curl").write_text(
        "#!/usr/bin/env bash\n"
        f'if [ "${{1:-}}" = "--version" ]; then python3 -B -c "{rec_py}" curl "$@"; {curl_ver}; fi\n'
        f"cat {tar_p}\nexit 0\n",
        encoding="utf-8",
    )
    (bin_dir / "curl").chmod(0o755)

    # Fake nvidia-smi (logs env on -L)
    nv_lines = [f"{i}, 0000:0{i}:00.0, {0 if i < n_free_gpus else 20000}" for i in range(8)]
    nv_busy = "" if n_free_gpus == 8 else "\n".join(f"0000:0{i}:00.0" for i in range(n_free_gpus, 8))
    nv_l = "exit 9" if nvsmi_list_fail else "echo 'GPU 0: Fake'; exit 0"
    (bin_dir / "nvidia-smi").write_text(
        "#!/usr/bin/env bash\n"
        f'if [ "${{1:-}}" = "-L" ]; then python3 -B -c "{rec_py}" nvidia-smi "$@"; {nv_l}; fi\n'
        'if [[ "$*" == *"query-compute-apps"* ]]; then\n'
        f"  cat <<'EOF'\n{nv_busy}\nEOF\n  exit 0\nfi\n"
        'if [[ "$*" == *"index,pci.bus_id,memory.used"* ]]; then\n'
        f"  cat <<'EOF'\n" + "\n".join(nv_lines) + "\nEOF\n  exit 0\nfi\n"
        "echo '0, 0 MiB'\nexit 0\n",
        encoding="utf-8",
    )
    (bin_dir / "nvidia-smi").chmod(0o755)

    prep_summ = _baseline_prep_summary()
    if prep_mismatch:
        prep_summ["selection"]["hw_total"] = 359
    prep_summ_json = json.dumps(prep_summ)
    shared_str = "True" if shared_prob else "False"
    zero_str = "True" if grader_always_zero else "False"
    vh_fail = "True" if vllm_help_fail else "False"

    py = env_dir / "bin/python"
    py.write_text(
        f"""#!/usr/bin/env python3
import json, os, sys, types
from pathlib import Path

args = [a for a in sys.argv[1:] if a != "-B"]
if "-m" in args and "vllm.entrypoints.openai.api_server" in args and "--help" in args:
    with open({str(env_trace)!r}, "a", encoding="utf-8") as f:
        f.write(json.dumps({{
            "cmd": "vllm_help",
            "args": args,
            "CVD": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "LD": os.environ.get("LD_LIBRARY_PATH"),
            "PP": os.environ.get("PYTHONPATH"),
        }}) + "\\n")
    if {vh_fail}:
        sys.stderr.write("SIMULATED_VLLM_CXXABI_ERROR\\n")
        raise SystemExit(1)
    print("usage: api_server.py")
    raise SystemExit(0)

if "-m" in args and "t090_closed_book.stage1_runner" in args:
    rd = Path(args[args.index("--run-dir") + 1])
    pd = rd / "prepared"
    pd.mkdir(parents=True, exist_ok=True)
    ps = json.loads({prep_summ_json!r})
    ps["binding_path"] = str(pd / "run_binding.json")
    (pd / "prep_summary.json").write_text(json.dumps(ps), encoding="utf-8")
    rows_a, rows_b = [], []
    for i in range(100):
        sid_a = f"SECRET_A_{{i:03d}}"
        sid_b = "SECRET_A_000" if ({shared_str} and i == 0) else f"SECRET_B_{{i:03d}}"
        for d in range(2):
            rows_a.append(json.dumps({{"source_id": sid_a, "dialogue_idx": d, "stats": {{"student_turns_kept": 5, "student_loss_turns": 4, "teacher_turns_kept": 4}}}}))
            rows_b.append(json.dumps({{"source_id": sid_b, "dialogue_idx": d, "stats": {{"student_turns_kept": 5, "student_loss_turns": 4, "teacher_turns_kept": 4}}}}))
    (pd / "train_examples_half_A.jsonl").write_text("\\n".join(rows_a) + "\\n", encoding="utf-8")
    (pd / "train_examples_half_B.jsonl").write_text("\\n".join(rows_b) + "\\n", encoding="utf-8")
    print("status: T090_PREP_DONE")
    raise SystemExit(0)

tb = types.ModuleType("t090_closed_book")
dc = types.ModuleType("t090_closed_book.deps_check")
dc.check_pinned_grading_deps = lambda **kw: {{"ok": True}}
sys.modules["t090_closed_book"] = tb
sys.modules["t090_closed_book.deps_check"] = dc

ed = types.ModuleType("eduardo")
eu = types.ModuleType("eduardo.utils")
def _grade(sol, gold):
    if {zero_str}:
        return {{"acc": 0.0, "incorrect_format": 0, "pred": ""}}
    if "\\\\boxed{{4}}" in sol:
        return {{"acc": 1.0, "incorrect_format": 0, "pred": "4"}}
    if "\\\\boxed{{5}}" in sol:
        return {{"acc": 0.0, "incorrect_format": 0, "pred": "5"}}
    return {{"acc": 0.0, "incorrect_format": 1, "pred": ""}}
eu.grade_math_answer = _grade
sys.modules["eduardo"] = ed
sys.modules["eduardo.utils"] = eu

if args and args[0] == "-":
    sys.argv = ["<stdin>"] + args[1:]
    exec(compile(sys.stdin.read(), "<stdin>", "exec"), {{"__name__": "__main__"}})
    raise SystemExit(0)
raise SystemExit(99)
""",
        encoding="utf-8",
    )
    py.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    return b, env, env_trace


def _run_wrapper(script: Path, fake_base: Path, env: dict, cli_args: list) -> subprocess.CompletedProcess:
    patched = script.read_text(encoding="ascii").replace(BASE_ORIG, str(fake_base))
    return subprocess.run(
        ["bash", "-s", "--"] + cli_args,
        input=patched,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )


class TestT090Stage1Wrappers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory()
        cls.td = Path(cls._td.name)
        cls.tar_ok = cls.td / "ok.tar.gz"
        cls.tar_nodone = cls.td / "nodone.tar.gz"
        _make_fake_tar(cls.tar_ok, run_stage1_exit0_no_done=False)
        _make_fake_tar(cls.tar_nodone, run_stage1_exit0_no_done=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _assert_same_env_triplet(self, trace_p: Path, *, exp_ld: str, exp_pp: str) -> None:
        rows = [json.loads(ln) for ln in trace_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        by_cmd = {r["cmd"]: r for r in rows}
        self.assertEqual(set(by_cmd.keys()), {"vllm_help", "curl", "nvidia-smi"}, f"trace={rows}")
        for cmd in ("vllm_help", "curl", "nvidia-smi"):
            r = by_cmd[cmd]
            self.assertEqual(r["CVD"], "", f"{cmd} CVD={r['CVD']!r}")
            self.assertEqual(r["LD"], exp_ld, f"{cmd} LD={r['LD']!r} != {exp_ld!r}")
            self.assertEqual(r["PP"], exp_pp, f"{cmd} PP={r['PP']!r} != {exp_pp!r}")

    def test_01_pure_ascii_and_no_banned_tokens(self) -> None:
        for sp in (S_FIRST, S_RESUME):
            raw = sp.read_bytes()
            self.assertTrue(all(x < 128 for x in raw), f"Non-ASCII in {sp}")
            txt = raw.decode("ascii")
            for pat in (r"(?<![-\w])rm\b", r"(?<![-\w])mv\b", r"(?<![-\w])sudo\b", r"(?<![-\w])kill\b", r"(?<![-\w])pkill\b", r"(?<![-\w])base64\b", r"(?<![-\w])eval\b", r"\bhashlib\b", r"\bsha256", r"\bmd5"):
                self.assertIsNone(re.search(pat, txt), f"Banned pattern {pat} in {sp}")

    def test_02_first_happy_path_and_same_env_for_all_3_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b, env, tr = _make_fake_env(Path(td), tar_p=self.tar_ok)
            env.update({"T090_LR": "9e-4", "PRO5000_BASE": "/evil", "PRO5000_EXTRA": "LEAK", "PYTHONPATH": "/evil", "LD_LIBRARY_PATH": "/evil"})
            p = _run_wrapper(S_FIRST, b, env, ["1.5"])
            self.assertEqual(p.returncode, 0, p.stdout)
            self.assertIn("stage1_rc=0", p.stdout)
            self.assertIn("env_selftest: ok=True vllm_help_rc=0 curl_ok=True nvidia_smi_ok=True same_env=True", p.stdout)
            self.assertIn(f"LD_LIB={b}/envs/pro5000-fast/lib ", p.stdout)
            self.assertIn(f"T090_ENV_KEYS=T090_RUN_DIR={b}/runs/t090_closed_book_v2,", p.stdout)
            self.assertIn("PRO5000_ENV_KEYS=\n", p.stdout)
            self.assertFalse((b / "runs/t090_closed_book_v2/adapters/student-ep1-A/OLD_MARKER").exists())
            self.assertTrue((b / "runs/t090_closed_book_v2/deps_l2s154/site/latex2sympy2.py").is_file())
            self.assertTrue((b / "runs/t090_closed_book_v1/adapters/student-ep1-A/OLD_MARKER").is_file())
            exp_pp = f"{b}/runs/t090_closed_book_v2/deps_l2s154/site:{b}/runs/t090_stage1_v2_src_e4bb3b4e:{b}/source/EduardoRL"
            self._assert_same_env_triplet(tr, exp_ld=f"{b}/envs/pro5000-fast/lib", exp_pp=exp_pp)

    def test_03_first_existing_v2_dir_stops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b, env, _ = _make_fake_env(Path(td), tar_p=self.tar_ok)
            (b / "runs/t090_closed_book_v2").mkdir(parents=True)
            p = _run_wrapper(S_FIRST, b, env, ["0"])
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn("run_dir_already_exists", p.stdout)

    def test_04_first_vllm_help_fail_stops_before_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b, env, tr = _make_fake_env(Path(td), tar_p=self.tar_ok, vllm_help_fail=True)
            p = _run_wrapper(S_FIRST, b, env, ["0"])
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn("vllm_api_server_help_failed", p.stdout)
            self.assertIn("SIMULATED_VLLM_CXXABI_ERROR", p.stdout)
            rows = [json.loads(ln) for ln in tr.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(rows[0]["cmd"], "vllm_help")
            self.assertEqual(rows[0]["LD"], f"{b}/envs/pro5000-fast/lib")

    def test_05_first_curl_check_fail_stops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b, env, _ = _make_fake_env(Path(td), tar_p=self.tar_ok, curl_version_fail=True)
            p = _run_wrapper(S_FIRST, b, env, ["0"])
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn("curl_check_failed", p.stdout)

    def test_06_first_nvidia_smi_check_fail_stops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b, env, _ = _make_fake_env(Path(td), tar_p=self.tar_ok, nvsmi_list_fail=True)
            p = _run_wrapper(S_FIRST, b, env, ["0"])
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn("nvidia_smi_check_failed", p.stdout)

    def test_07_first_low_net_quota_stops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b, env, _ = _make_fake_env(Path(td), tar_p=self.tar_ok)
            p = _run_wrapper(S_FIRST, b, env, ["4.5"])
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn("quota_net_free_below_2gib", p.stdout)

    def test_08_first_prep_summary_mismatch_stops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b, env, _ = _make_fake_env(Path(td), tar_p=self.tar_ok, prep_mismatch=True)
            p = _run_wrapper(S_FIRST, b, env, ["0"])
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn("prep_summary_mismatch", p.stdout)

    def test_09_first_shared_source_id_stops_without_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b, env, _ = _make_fake_env(Path(td), tar_p=self.tar_ok, shared_prob=True)
            p = _run_wrapper(S_FIRST, b, env, ["0"])
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn("half_overlap_check_failed shared=1", p.stdout)
            self.assertNotIn("SECRET_", p.stdout)

    def test_10_first_always_zero_grader_stops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b, env, _ = _make_fake_env(Path(td), tar_p=self.tar_ok, grader_always_zero=True)
            p = _run_wrapper(S_FIRST, b, env, ["0"])
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn("grader_selftest_failed", p.stdout)

    def test_11_first_five_free_gpus_stops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b, env, _ = _make_fake_env(Path(td), tar_p=self.tar_ok, n_free_gpus=5)
            p = _run_wrapper(S_FIRST, b, env, ["0"])
            self.assertEqual(p.returncode, 3, p.stdout)
            self.assertIn("need 6 free GPUs", p.stdout)

    def test_12_first_exit0_without_done_becomes_rc4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b, env, _ = _make_fake_env(Path(td), tar_p=self.tar_nodone)
            p = _run_wrapper(S_FIRST, b, env, ["0"])
            self.assertEqual(p.returncode, 4, p.stdout)
            self.assertIn("seen_t090_stage1_done=0", p.stdout)

    def test_13_resume_happy_path_and_same_env_for_all_3_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b, env, tr = _make_fake_env(Path(td), tar_p=self.tar_ok, old_v2_run=True, old_calls=62496, old_fails=5)
            env.update({"T090_LR": "9e-4", "PRO5000_EXTRA": "LEAK", "LD_LIBRARY_PATH": "/evil"})
            p = _run_wrapper(S_RESUME, b, env, ["1.0"])
            self.assertEqual(p.returncode, 0, p.stdout)
            self.assertIn("resume_rc=0", p.stdout)
            self.assertIn("env_selftest: ok=True vllm_help_rc=0 curl_ok=True nvidia_smi_ok=True same_env=True", p.stdout)
            self.assertIn(f"LD_LIB={b}/envs/pro5000-fast/lib ", p.stdout)
            self.assertIn(f"T090_ENV_KEYS=T090_RUN_DIR={b}/runs/t090_closed_book_v2_resume1,", p.stdout)
            self.assertIn("first_calls=62496 first_failures=5 resume_calls=32 resume_failures=1 total_calls=62528 total_failures=6", p.stdout)
            exp_pp = f"{b}/runs/t090_closed_book_v2_resume1/deps_l2s154/site:{b}/runs/t090_stage1_v2_resume1_src_e4bb3b4e:{b}/source/EduardoRL"
            self._assert_same_env_triplet(tr, exp_ld=f"{b}/envs/pro5000-fast/lib", exp_pp=exp_pp)

    def test_14_resume_vllm_help_fail_and_calls_lt_62496_stop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b, env, _ = _make_fake_env(Path(td), tar_p=self.tar_ok, old_v2_run=True, vllm_help_fail=True)
            p = _run_wrapper(S_RESUME, b, env, ["0"])
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn("vllm_api_server_help_failed", p.stdout)
        with tempfile.TemporaryDirectory() as td:
            b, env, _ = _make_fake_env(Path(td), tar_p=self.tar_ok, old_v2_run=True, old_calls=62495, old_fails=5)
            p = _run_wrapper(S_RESUME, b, env, ["0"])
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn("min_calls=62496", p.stdout)


if __name__ == "__main__":
    unittest.main()
