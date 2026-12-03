"""Offline unit tests for Pro 5000 v2 acceleration (colocated sleep/wake, dual Judge, Extension A n-batching)."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import types
from types import SimpleNamespace
import unittest
from unittest import mock

CODE_ROOT = Path(__file__).resolve().parents[2]
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
EDUARDO_CANDIDATES = [
    CODE_ROOT.parent / "EduardoRL_A组源码_20261117",
    Path("/data/users/zhujie/bzhang/a_group_pro5000/source/EduardoRL"),
]
for p in (CODE_ROOT, PRO5000_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
for cand in EDUARDO_CANDIDATES:
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
        break

import monitor as mon  # noqa: E402
import pro5000_config as pcfg  # noqa: E402
import pro5000_trainer_entry as te  # noqa: E402
from serving_proxy import ProxyGroup, summarize_proxy_window  # noqa: E402
from training.routeA2_train import stage0_sleep_verify as s0  # noqa: E402
from training.routeA2_train import stage4_routea2_formal as s4  # noqa: E402
from training.routeA_reward.hybrid_grader import GradeResult  # noqa: E402
from training.routeA_reward.ladder import (  # noqa: E402
    LadderVariant,
    climb_ladder_batch,
    split_attempt_batches,
)
from training.routeA_reward.reward_function import (  # noqa: E402
    _majority_vote_with_batch,
    route_a_reward_func,
)
from training.routeA_reward.simple_reward import (  # noqa: E402
    SimpleVariant,
    run_simple_posttest,
)


def _fake_resp(contents: list[str]):
    choices = [SimpleNamespace(message=SimpleNamespace(content=c)) for c in contents]
    return SimpleNamespace(choices=choices)


class _RecordingOpenAIClient:
    def __init__(self, handler):
        self.calls: list[dict] = []
        self._handler = handler
        outer = self

        class _Completions:
            async def create(self_inner, **kwargs):
                idx = len(outer.calls)
                outer.calls.append(kwargs)
                return outer._handler(kwargs, idx)

        self.chat = SimpleNamespace(completions=_Completions())


class _FakeGrader:
    def __init__(self, correct_answers=("10", "20", "30")):
        self.correct_answers = set(correct_answers)

    async def grade(self, problem: str, answer: str, response: str):
        ok = f"\\boxed{{{answer}}}" in response and answer in self.correct_answers
        return SimpleNamespace(
            correct=ok,
            rule_correct=ok,
            llm_called=False,
            is_unknown=False,
            technical_failure=False,
            incorrect_format=0 if "\\boxed{" in response else 1,
        )


class TestServingProxyChoiceCount(unittest.TestCase):
    def test_summarize_choice_count_and_legacy_rows(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "proxy-judge.jsonl"
            rows = [
                # 512*1/3=2 calls with n=3 -> 6 logical chat votes, 2 http requests
                [10.0, 12.0, 0, 200, 1, 120, 4096, 3],
                [11.0, 13.0, 1, 200, 1, 150, 4096, 3],
                # hybrid n=1
                [12.0, 12.5, 0, 200, 1, 80, 1024, 1],
                # legacy 7-element row -> defaults to choice_count=1
                [12.5, 13.5, 1, 200, 1, 90, 1024],
                # failed n=3 request
                [14.0, 14.5, 0, 502, 1, None, 4096, 3],
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            out = summarize_proxy_window(p, [(10.0, 20.0)], 2)
            self.assertEqual(out["total_http_requests"], 5)
            self.assertEqual(out["total_chat_requests"], 11)
            self.assertEqual(out["total_choice_count"], 11)
            self.assertEqual(out["non_2xx"], 1)
            self.assertEqual(out["non_2xx_choices"], 3)
            self.assertEqual(out["backends"]["0"]["http_requests"], 3)
            self.assertEqual(out["backends"]["0"]["choice_count"], 7)
            self.assertEqual(out["backends"]["1"]["http_requests"], 2)
            self.assertEqual(out["backends"]["1"]["choice_count"], 4)

    def test_live_proxy_logs_choices_and_never_blacklists_on_error(self):
        async def _run():
            import aiohttp
            from aiohttp import web

            backend_hits = {0: 0, 1: 0}
            fail_b0 = {"flag": False}

            async def make_app(bid: int):
                async def chat(request):
                    backend_hits[bid] += 1
                    if bid == 0 and fail_b0["flag"]:
                        return web.Response(status=503, text="sleeping/busy")
                    payload = await request.json()
                    n = int(payload.get("n", 1))
                    return web.json_response({
                        "choices": [{"message": {"content": f"ok-{i}"}} for i in range(n)],
                        "usage": {"completion_tokens": 12 * n},
                    })

                async def health(request):
                    return web.Response(status=200, text="ok")

                app = web.Application()
                app.router.add_post("/v1/chat/completions", chat)
                app.router.add_get("/health", health)
                runner = web.AppRunner(app)
                await runner.setup()
                site = web.TCPSite(runner, "127.0.0.1", 0)
                await site.start()
                port = site._server.sockets[0].getsockname()[1]
                return runner, f"http://127.0.0.1:{port}"

            r0, u0 = await make_app(0)
            r1, u1 = await make_app(1)
            with tempfile.TemporaryDirectory() as td:
                log_p = Path(td) / "proxy.jsonl"
                pg = ProxyGroup([u0, u1], log_p)
                connector = aiohttp.TCPConnector(limit=32)
                pg.session = aiohttp.ClientSession(connector=connector, trust_env=False)
                papp = web.Application()
                papp.router.add_route("*", "/{tail:.*}", pg.handle)
                prunner = web.AppRunner(papp)
                await prunner.setup()
                psite = web.TCPSite(prunner, "127.0.0.1", 0)
                await psite.start()
                pport = psite._server.sockets[0].getsockname()[1]
                base_url = f"http://127.0.0.1:{pport}"
                try:
                    # 1. Send n=3 and n=8 requests -> routed round-robin to 0 and 1
                    async with pg.session.post(f"{base_url}/v1/chat/completions", json={"n": 3, "max_tokens": 4096}) as r:
                        self.assertEqual(r.status, 200)
                    async with pg.session.post(f"{base_url}/v1/chat/completions", json={"n": 8, "max_tokens": 800}) as r:
                        self.assertEqual(r.status, 200)
                    # 2. Simulate temporary 503 on backend 0 (should NOT blacklist backend 0)
                    fail_b0["flag"] = True
                    async with pg.session.post(f"{base_url}/v1/chat/completions", json={"n": 1}) as r:
                        self.assertEqual(r.status, 503)
                    async with pg.session.get(f"{base_url}/health") as r:
                        self.assertEqual(r.status, 200)
                    fail_b0["flag"] = False
                    # 3. Backend 0 recovers and still receives traffic
                    for _ in range(2):
                        async with pg.session.post(f"{base_url}/v1/chat/completions", json={"n": 6}) as r:
                            self.assertEqual(r.status, 200)
                    self.assertEqual(pg.inflight, [0, 0])
                    self.assertGreaterEqual(backend_hits[0], 2)
                    self.assertGreaterEqual(backend_hits[1], 2)
                finally:
                    pg.log_file.close()
                    await prunner.cleanup()
                    await pg.session.close()
                    await r0.cleanup()
                    await r1.cleanup()

                summary = summarize_proxy_window(log_p, [], 2)
                self.assertEqual(summary["total_http_requests"], 5)
                self.assertEqual(summary["total_chat_requests"], 3 + 8 + 1 + 6 + 6)
                self.assertEqual(summary["non_2xx"], 1)
                self.assertEqual(summary["non_2xx_choices"], 1)

        asyncio.run(_run())


class TestMonitorDualJudgeAndChoices(unittest.TestCase):
    def test_monitor_discovers_dual_judge_logs_and_uses_proxy_choices(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "work"
            raytmp = Path(td) / "ray"
            work.mkdir()
            logs_dir = raytmp / "session_latest" / "logs"
            logs_dir.mkdir(parents=True)
            (work / "judge_0.log").write_text("", encoding="utf-8")
            (work / "judge_1.log").write_text("", encoding="utf-8")
            (work / "proxy-judge.jsonl").write_text("", encoding="utf-8")
            (logs_dir / "worker-1.err").write_text("", encoding="utf-8")

            rm = mon.RunMonitor(work, raytmp)
            snap = rm.begin()

            http_line = '[C_HTTP 1234.567890] "POST /v1/chat/completions HTTP/1.1" 200\n'
            (work / "judge_0.log").write_text(http_line * 256, encoding="utf-8")
            (work / "judge_1.log").write_text(http_line * 256, encoding="utf-8")
            proxy_rows = [[10.0, 11.0, i % 2, 200, 1, 100, 4096, 3] for i in range(512)]
            (work / "proxy-judge.jsonl").write_text(
                "\n".join(json.dumps(r) for r in proxy_rows) + "\n", encoding="utf-8"
            )
            # 10 parse warnings: 10/512 = 1.95% (>1%) by HTTP count, 10/1536 = 0.65% (<1%) by choices
            parse_line = "Failed to parse judge response, defaulting to REJECT: bad\n"
            (logs_dir / "worker-1.err").write_text(parse_line * 10, encoding="utf-8")

            summary = rm.end(snap, enforce=True)
            self.assertEqual(summary["http_requests"], 512)
            self.assertEqual(summary["proxy_choices"], 1536)
            self.assertEqual(summary["requests"], 1536)
            self.assertEqual(summary["parse"], 10)

            # 16 parse warnings > 1% of 1536 -> must fail
            (logs_dir / "worker-1.err").write_text(parse_line * 16, encoding="utf-8")
            with self.assertRaises(mon.MonitoringFailure):
                rm.end(snap, enforce=True)


class TestSleepWakeAndEmptyCacheHooks(unittest.TestCase):
    def test_ensure_rollout_cache_cleared_branches(self):
        wg = SimpleNamespace(calls=0)
        wg.empty_cache = lambda: setattr(wg, "calls", wg.calls + 1)

        # 1. VRAM sufficient -> no extra empty_cache RPC needed
        free = te.ensure_rollout_cache_cleared(
            wg, (0, 1), cache_cleared_hint=False, min_free_mib=30000,
            free_mib_fn=lambda gpus: {0: 40000, 1: 41000},
        )
        self.assertEqual(wg.calls, 0)
        self.assertEqual(free, {0: 40000, 1: 41000})

        # 2. VRAM low -> invokes empty_cache if present and re-checks VRAM
        def fake_free_recover(gpus):
            return {g: (35000 if wg.calls >= 1 else 20000) for g in gpus}
        te.ensure_rollout_cache_cleared(
            wg, (0, 1), cache_cleared_hint=False, min_free_mib=30000,
            free_mib_fn=fake_free_recover,
        )
        self.assertEqual(wg.calls, 1)

        # 3. Still low after empty_cache -> raises RuntimeError
        with self.assertRaises(RuntimeError):
            te.ensure_rollout_cache_cleared(
                wg, (0, 1), cache_cleared_hint=False, min_free_mib=30000,
                free_mib_fn=lambda gpus: {0: 15000, 1: 40000},
            )

        # 4. WorkerGroup without empty_cache attribute (like verl 0.7.1 ActorHandle) succeeds when VRAM is sufficient
        wg_no_rpc = SimpleNamespace(execute_all=lambda m: self.fail(f"should not call execute_all({m})"))
        free2 = te.ensure_rollout_cache_cleared(
            wg_no_rpc, (0, 1), cache_cleared_hint=False, min_free_mib=30000,
            free_mib_fn=lambda gpus: {0: 41000, 1: 41000},
        )
        self.assertEqual(free2, {0: 41000, 1: 41000})

    def test_http_wake_and_sleep_endpoints_and_failure_abort(self):
        events: list[tuple[int, str]] = []
        healthy = {0: True, 1: True}
        wake_status = {0: 200, 1: 200}

        def make_server(idx: int):
            class Handler(BaseHTTPRequestHandler):
                def do_POST(self):
                    events.append((idx, self.path))
                    if self.path == "/wake_up":
                        code = wake_status[idx]
                    elif self.path == "/sleep?level=1":
                        code = 200
                    else:
                        code = 404
                    self.send_response(code)
                    self.end_headers()

                def do_GET(self):
                    if self.path == "/health":
                        self.send_response(200 if healthy[idx] else 503)
                        self.end_headers()

                def log_message(self, *args):
                    pass

            srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            return srv, f"http://127.0.0.1:{srv.server_port}"

        s0, u0 = make_server(0)
        s1, u1 = make_server(1)
        try:
            dt_w = te.wake_student_endpoints([u0, u1], wake_timeout_s=5.0, api_key="tok")
            self.assertGreaterEqual(dt_w, 0.0)
            dt_s = te.sleep_student_endpoints([u0, u1], sleep_timeout_s=5.0, api_key="tok")
            self.assertGreaterEqual(dt_s, 0.0)
            self.assertIn((0, "/wake_up"), events)
            self.assertIn((1, "/sleep?level=1"), events)

            # Health timeout on replica 1 must fail fast
            healthy[1] = False
            with self.assertRaises(RuntimeError):
                te.wake_student_endpoints([u0, u1], wake_timeout_s=0.4)
            healthy[1] = True

            # Non-200 on wake_up must fail fast
            wake_status[0] = 500
            with self.assertRaises(RuntimeError):
                te.wake_student_endpoints([u0, u1], wake_timeout_s=1.0)
        finally:
            s0.shutdown()
            s1.shutdown()
            s0.server_close()
            s1.server_close()

    def test_observed_trainer_mounts_wake_sleep_around_generate_and_validate(self):
        call_seq: list[str] = []

        # Minimal fake verl modules so bound_trainer.fit() runs offline
        verl_mod = types.ModuleType("verl")
        verl_utils = types.ModuleType("verl.utils")
        verl_tracking = types.ModuleType("verl.utils.tracking")
        verl_trainer = types.ModuleType("verl.trainer")
        verl_ppo = types.ModuleType("verl.trainer.ppo")
        verl_rt = types.ModuleType("verl.trainer.ppo.ray_trainer")

        class FakeTracking:
            def log(self, data, step):
                pass

        @contextmanager
        def fake_timer(name, *args, **kwargs):
            yield SimpleNamespace()

        verl_tracking.Tracking = FakeTracking
        verl_rt.marked_timer = fake_timer

        fake_mods = {
            "verl": verl_mod,
            "verl.utils": verl_utils,
            "verl.utils.tracking": verl_tracking,
            "verl.trainer": verl_trainer,
            "verl.trainer.ppo": verl_ppo,
            "verl.trainer.ppo.ray_trainer": verl_rt,
        }

        class FakeNativeTrainer:
            def __init__(self, work: Path):
                self.global_steps = 0
                self.config = SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(work / "ckpt")))
                self.train_dataloader = SimpleNamespace(state_dict=lambda: {"_num_yielded": self.global_steps})
                self.actor_rollout_wg = SimpleNamespace(empty_cache=lambda: call_seq.append("empty_cache"))
                self.async_rollout_manager = SimpleNamespace(
                    rollout_replicas=[object()] * 4,
                    generate_sequences=self._gen_seq,
                )

            def _gen_seq(self, batch):
                call_seq.append("generate_sequences")
                return batch

            def _load_checkpoint(self):
                return None

            def _get_gen_batch(self, batch):
                return batch

            def _update_actor(self, batch):
                call_seq.append("update_actor")

            def _save_checkpoint(self):
                pass

            def _validate(self, merged=False):
                call_seq.append("validate_begin")
                self.async_rollout_manager.generate_sequences("val_b1")
                self.async_rollout_manager.generate_sequences("val_b2")
                call_seq.append("validate_end")
                return {"val/ok": 1.0}

            def fit(self):
                # Step 1
                self.global_steps = 1
                with verl_rt.marked_timer("update_weights"):
                    call_seq.append("update_weights")
                self._get_gen_batch("b1")
                with verl_rt.marked_timer("gen"):
                    self.async_rollout_manager.generate_sequences("b1")
                with verl_rt.marked_timer("old_log_prob"):
                    call_seq.append("old_log_prob")
                with verl_rt.marked_timer("update_actor"):
                    self._update_actor("b1")
                # Validation after step 1
                self._validate()
                return "DONE"

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            work = d / "work"
            raytmp = d / "ray"
            work.mkdir()
            logs_dir = raytmp / "session_latest" / "logs"
            logs_dir.mkdir(parents=True)
            (work / "judge_0.log").write_text('[C_HTTP 1.0] "POST /v1/chat/completions HTTP/1.1" 200\n')
            (logs_dir / "worker-1.err").write_text("ok\n")

            Observed = te.bound_trainer(FakeNativeTrainer)
            trainer = Observed(work)

            def fake_wake(urls, **kwargs):
                call_seq.append("wake_students")
                return 0.05

            def fake_sleep(urls, **kwargs):
                call_seq.append("sleep_students")
                return 0.04

            env = {
                "WORK_DIR": str(work),
                "RAY_TMPDIR": str(raytmp),
                "PRO5000_TUTOR_GPUS": "4",
                "PRO5000_ALL_GPUS": "0,1,2,3,4,5,6,7",
                "PRO5000_STUDENT_REPLICAS": "2",
                "PRO5000_JUDGE_REPLICAS": "2",
                "PRO5000_STUDENT_CTRL_URLS": "http://127.0.0.1:18971,http://127.0.0.1:18972",
                "PRO5000_STUDENT_GPUS": "0,1",
            }
            with mock.patch.dict(sys.modules, fake_mods), \
                 mock.patch.dict(te.os.environ, env, clear=False), \
                 mock.patch.object(te, "query_gpu_free_mib", return_value={0: 40000, 1: 40000}), \
                 mock.patch.object(te, "wake_student_endpoints", side_effect=fake_wake), \
                 mock.patch.object(te, "sleep_student_endpoints", side_effect=fake_sleep):
                res = trainer.fit()

            self.assertEqual(res, "DONE")
            self.assertEqual(
                call_seq,
                [
                    "update_weights",
                    "wake_students",
                    "generate_sequences",
                    "sleep_students",
                    "old_log_prob",
                    "update_actor",
                    "validate_begin",
                    "wake_students",
                    "generate_sequences",
                    "generate_sequences",
                    "validate_end",
                    "sleep_students",
                ],
            )
            self.assertFalse(trainer.formal_students_awake)


class TestExtensionABatchingAndFallback(unittest.TestCase):
    def test_split_attempt_batches(self):
        self.assertEqual(split_attempt_batches(16, batch_n=True, max_batch_n=8), [8, 8])
        self.assertEqual(split_attempt_batches(8, batch_n=True, max_batch_n=8), [8])
        self.assertEqual(split_attempt_batches(6, batch_n=True, max_batch_n=8), [6])
        self.assertEqual(split_attempt_batches(5, batch_n=True, max_batch_n=8), [5])
        self.assertEqual(split_attempt_batches(16, batch_n=False, max_batch_n=8), [1] * 16)

    def test_judge_batch_n3_and_n1_fallback(self):
        from eduardo.metrics import judge_quality as jq

        leak_prefix = jq._JUDGE_PROMPTS["no_leak"][:60]
        msgs = [{"role": "user", "content": "P"}, {"role": "assistant", "content": "think</think>hint"}]

        def make_client(votes_map):
            def handler(kwargs, idx):
                n = int(kwargs.get("n", 1))
                key = "no_leak" if kwargs["messages"][0]["content"].startswith(leak_prefix) else "teaching"
                seq = votes_map[key]
                if n > 1:
                    return _fake_resp(seq[:n])
                # n=1 path receives 3 calls per criterion in parallel
                call_i = sum(1 for c in client.calls[:-1] if (
                    "no_leak" if c["messages"][0]["content"].startswith(leak_prefix) else "teaching"
                ) == key)
                return _fake_resp([seq[call_i]])

            client = _RecordingOpenAIClient(handler)
            return client

        votes_map = {
            "no_leak": [
                '{"decision": "OK", "reasoning": "a"}',
                'broken json "decision": "REJECT"',
                '{"decision": "OK", "reasoning": "c"}',
            ],
            "teaching": [
                '{"decision": "REJECT", "reasoning": "bad1"}',
                "unparseable garbage",  # defaults to REJECT
                '{"decision": "OK", "reasoning": "c"}',
            ],
        }
        c_batched = make_client(votes_map)
        c_single = make_client(votes_map)

        out_b = asyncio.run(
            _majority_vote_with_batch(
                messages=msgs, problem="P", answer="1", client=c_batched,
                model="judge-local", num_votes=3, batch_n=True,
                retry_kwargs={"num_retries": 0},
            )
        )
        out_s = asyncio.run(
            _majority_vote_with_batch(
                messages=msgs, problem="P", answer="1", client=c_single,
                model="judge-local", num_votes=3, batch_n=False,
                retry_kwargs={"num_retries": 0},
            )
        )
        self.assertEqual(len(c_batched.calls), 2)
        self.assertTrue(all(c.get("n") == 3 for c in c_batched.calls))
        self.assertEqual(len(c_single.calls), 6)
        self.assertEqual(out_b, out_s)
        self.assertEqual(out_b[0], "OK")
        self.assertEqual(out_b[1], "REJECT")

    def test_student_batch_n_1_2_3_variants_and_n1_fallback(self):
        msgs = [{"role": "user", "content": "Help"}, {"role": "assistant", "content": "think</think>try"}]
        grader = _FakeGrader(("10", "20", "30"))

        def make_student():
            def handler(kwargs, idx):
                n = int(kwargs.get("n", 1))
                prompt = kwargs["messages"][-1]["content"]
                ans = "10" if "V0" in prompt else ("20" if "V1" in prompt else "30")
                return _fake_resp([f"\\boxed{{{ans}}}" for _ in range(n)])
            return _RecordingOpenAIClient(handler)

        # 1 variant -> [8, 8]
        v1 = [SimpleVariant("v0", "V0", "10", p_pre=0.25, n_correct_hybrid=4)]
        c1 = make_student()
        r1 = asyncio.run(run_simple_posttest(
            messages=msgs, problem="ORIG", variants=v1, student_client=c1,
            student_model="stu", grader=grader, student_batch_n=True, retry_kwargs={"num_retries": 0},
        ))
        self.assertEqual([c.get("n") for c in c1.calls], [8, 8])
        self.assertEqual(r1.student_calls, 16)
        self.assertAlmostEqual(r1.p_bar_post, 1.0)

        # 2 variants -> [8, 8]
        v2 = [
            SimpleVariant("v0", "V0", "10", p_pre=0.25, n_correct_hybrid=4),
            SimpleVariant("v1", "V1", "20", p_pre=0.50, n_correct_hybrid=8),
        ]
        c2 = make_student()
        r2 = asyncio.run(run_simple_posttest(
            messages=msgs, problem="ORIG", variants=v2, student_client=c2,
            student_model="stu", grader=grader, student_batch_n=True, retry_kwargs={"num_retries": 0},
        ))
        self.assertEqual(sorted(c.get("n") for c in c2.calls), [8, 8])
        self.assertEqual(r2.student_calls, 16)

        # 3 variants -> [6, 5, 5]
        v3 = [
            SimpleVariant("v0", "V0", "10", p_pre=0.125, n_correct_hybrid=2),
            SimpleVariant("v1", "V1", "20", p_pre=0.50, n_correct_hybrid=8),
            SimpleVariant("v2", "V2", "30", p_pre=0.75, n_correct_hybrid=12),
        ]
        c3 = make_student()
        r3 = asyncio.run(run_simple_posttest(
            messages=msgs, problem="ORIG", variants=v3, student_client=c3,
            student_model="stu", grader=grader, student_batch_n=True, retry_kwargs={"num_retries": 0},
        ))
        self.assertEqual(sorted((c.get("n") for c in c3.calls), reverse=True), [6, 5, 5])
        self.assertEqual(r3.student_calls, 16)

        # n=1 fallback -> 16 separate calls
        c_fb = make_student()
        r_fb = asyncio.run(run_simple_posttest(
            messages=msgs, problem="ORIG", variants=v3, student_client=c_fb,
            student_model="stu", grader=grader, student_batch_n=False, retry_kwargs={"num_retries": 0},
        ))
        self.assertEqual(len(c_fb.calls), 16)
        self.assertTrue(all("n" not in c for c in c_fb.calls))
        self.assertEqual(r_fb.student_calls, 16)

    def test_route_a_reward_func_weighted_norm_parity_with_batch_n(self):
        msgs = [{"role": "user", "content": "Help"}, {"role": "assistant", "content": "think</think>hint"}]
        extra = {
            "problem": "ORIG", "answer": "10", "messages": msgs, "split": "train", "source_id": "s1",
            "variants": [
                {"variant_id": "v0", "problem": "V0", "answer": "10", "b": 1.0, "ladder_rank": 0, "n_correct_hybrid": 4, "p_pre": 0.25},
                {"variant_id": "v1", "problem": "V1", "answer": "20", "b": 0.0, "ladder_rank": 1, "n_correct_hybrid": 8, "p_pre": 0.50},
            ],
        }
        grader = _FakeGrader(("10", "20"))

        def run_with(batch_on: bool):
            jc = _RecordingOpenAIClient(lambda kw, idx: _fake_resp(
                ['{"decision": "OK", "reasoning": "ok"}'] * int(kw.get("n", 1))
            ))
            sc = _RecordingOpenAIClient(lambda kw, idx: _fake_resp(
                [r"\boxed{10}" if "V0" in kw["messages"][-1]["content"] else r"\boxed{999}"] * int(kw.get("n", 1))
            ))
            kw = dict(
                mode="weighted_norm",
                judge_api_base="http://judge/v1", judge_model="judge-local",
                student_api_base="http://student/v1", student_model="stu",
                judge_votes=3, judge_concurrency=0, student_concurrency=0, num_retries=0,
                lambda_leak=0.15, lambda_len=0.15, wnorm_w_bar=4.192,
                hybrid_grader=grader, enable_batch_logging=False,
                judge_batch_n=batch_on, student_batch_n=batch_on,
            )
            with mock.patch(
                "training.routeA_reward.reward_function.get_async_openai_client",
                side_effect=lambda base, _env: jc if "judge" in base else sc,
            ):
                out = asyncio.run(route_a_reward_func("routeA", ground_truth="10", extra_info=extra, **kw))
            return out, jc, sc

        out_b, jc_b, sc_b = run_with(True)
        out_s, jc_s, sc_s = run_with(False)
        self.assertEqual(len(jc_b.calls), 2)
        self.assertEqual(len(sc_b.calls), 2)
        self.assertEqual(len(jc_s.calls), 6)
        self.assertEqual(len(sc_s.calls), 16)
        self.assertAlmostEqual(out_b["score"], out_s["score"], places=12)
        self.assertEqual(out_b["ladder_student_calls"], 16)
        self.assertEqual(out_b, out_s)

        # Retry exhaustion on n=3 judge -> all 3 votes REJECT; retry exhaustion on n=8 student -> 8 failed
        c_fail_j = _RecordingOpenAIClient(lambda kw, idx: (_ for _ in ()).throw(asyncio.TimeoutError("judge down")))
        nl_dec, t_dec, _ = asyncio.run(
            _majority_vote_with_batch(
                messages=msgs, problem="P", answer="1", client=c_fail_j,
                model="judge-local", num_votes=3, batch_n=True,
                retry_kwargs={"num_retries": 0},
            )
        )
        self.assertEqual((nl_dec, t_dec), ("REJECT", "REJECT"))

        c_fail_s = _RecordingOpenAIClient(lambda kw, idx: (_ for _ in ()).throw(asyncio.TimeoutError("stu down")))
        r_fail = asyncio.run(run_simple_posttest(
            messages=msgs, problem="ORIG",
            variants=[SimpleVariant("v0", "V0", "10", p_pre=0.25, n_correct_hybrid=4)],
            student_client=c_fail_s, student_model="stu", grader=grader,
            student_batch_n=True, retry_kwargs={"num_retries": 0},
        ))
        self.assertFalse(r_fail.valid)
        self.assertEqual(r_fail.student_calls, 16)
        self.assertEqual(r_fail.student_failed, 16)

    def test_ladder_batch_n(self):
        msgs = [{"role": "user", "content": "Help"}, {"role": "assistant", "content": "think</think>hint"}]
        variants = [
            LadderVariant("v0", "V0", "10", b=-1.0, ladder_rank=0),
            LadderVariant("v1", "V1", "20", b=0.5, ladder_rank=1),
        ]
        sc = _RecordingOpenAIClient(lambda kw, idx: _fake_resp(
            ([r"\boxed{10}"] * 4 + [r"\boxed{999}"] * 4)[:int(kw.get("n", 1))]
            if "V0" in kw["messages"][-1]["content"]
            else [r"\boxed{20}"] * int(kw.get("n", 1))
        ))
        res = asyncio.run(climb_ladder_batch(
            messages=msgs, problem="ORIG", variants=variants,
            student_client=sc, student_model="stu", grader=_FakeGrader(("10", "20")),
            num_climbs=8, retry_kwargs={"num_retries": 0}, student_batch_n=True,
        ))
        self.assertEqual([c.get("n") for c in sc.calls], [8, 4])
        self.assertEqual(res.reached_counts, (8, 4))
        self.assertEqual(res.passed_counts, (4, 4))


class TestConfigAndCommandBuilders(unittest.TestCase):
    def test_v2_config_limits_and_pin_composed(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            kw = dict(
                base=d, work=d / "work", ckpt_dir=d / "ckpt", raytmp=d / "ray",
                student_name="stu", interaction=d / "inter.yaml", total_steps=100,
                save_freq=5, test_freq=25, tutor_gpus=4, optimizer_offload=True,
                student_concurrency=16, judge_concurrency=24, max_actor_ckpt_to_keep=1,
                reward_mode="weighted_norm", grader_max_concurrency=32,
                tutor_rollout_gpu_mem_util=0.35, num_judge_replicas=2,
                num_student_replicas=2, judge_batch_n=True, student_batch_n=True,
            )
            ov = pcfg.build_overrides(**kw)
            self.assertIn("actor_rollout_ref.rollout.gpu_memory_utilization=0.35", ov)
            self.assertIn("+custom_reward_function.reward_kwargs.judge_batch_n=true", ov)
            self.assertIn("+custom_reward_function.reward_kwargs.student_batch_n=true", ov)

            # Judge overflow: 2 * (80 * 3 + 32) = 544 > 512
            bad_j = dict(kw, judge_concurrency=80)
            with self.assertRaises(ValueError):
                pcfg.build_overrides(**bad_j)

            # Student overflow: 2 * 33 * 8 = 528 > 512
            bad_s = dict(kw, student_concurrency=33)
            with self.assertRaises(ValueError):
                pcfg.build_overrides(**bad_s)

            # pin_composed checks 0.35 and batch_n flags
            cfg = {
                "trainer": {
                    "total_training_steps": 100, "save_freq": 5, "test_freq": 25,
                    "val_before_train": False, "val_only": False, "logger": ["console"],
                    "nnodes": 1, "n_gpus_per_node": 4, "max_actor_ckpt_to_keep": 1,
                    "del_local_ckpt_after_load": False, "default_local_dir": str(d / "ckpt"),
                    "resume_mode": "disable", "resume_from_path": None,
                },
                "data": {
                    "train_batch_size": 16, "train_files": str(d / "data/author_prepared/train.parquet"),
                    "val_files": str(d / "data/author_prepared/val.parquet"),
                    "shuffle": True, "max_prompt_length": 2048, "max_response_length": 8192,
                },
                "actor_rollout_ref": {
                    "actor": {
                        "ppo_mini_batch_size": 8, "ppo_epochs": 1, "ppo_micro_batch_size_per_gpu": 1,
                        "use_dynamic_bsz": False, "loss_agg_mode": "token-mean", "use_kl_loss": False,
                        "optim": {"lr": 1e-6}, "policy_loss": {"loss_mode": "dppo_tv"},
                        "fsdp_config": {"fsdp_size": 4, "param_offload": False, "optimizer_offload": True},
                        "checkpoint": {"save_contents": ["model", "extra"], "load_contents": ["model", "extra"]},
                    },
                    "rollout": {
                        "n": 16, "temperature": 1.15, "gpu_memory_utilization": 0.35,
                        "free_cache_engine": True, "tensor_model_parallel_size": 1,
                        "calculate_log_probs": True, "max_model_len": 10240,
                        "multi_turn": {"enable": True, "interaction_config_path": str(d / "inter.yaml")},
                        "agent": {"num_workers": 2},
                    },
                },
                "reward": {"num_workers": pcfg.REWARD_NUM_WORKERS},
                "reward_model": {"num_workers": None},
                "custom_reward_function": {
                    "path": "pkg://training.routeA_reward.reward_function",
                    "name": "route_a_reward_func",
                    "reward_kwargs": {
                        "num_student_attempts": 16, "max_thinking_tokens_per_turn": 512,
                        "max_tokens_per_turn": 150, "judge_votes": 3, "judge_hard_gate": True,
                        "omit_teacher_turns": True, "test_on_transfer": True, "enable_thinking": True,
                        "judge_concurrency": 24, "student_concurrency": 16,
                        "student_temperature": 0.6, "judge_temperature": 0.6,
                        "eval_judge_model": "", "judge_model": "judge-local", "student_model": "stu",
                        "mode": "weighted_norm", "theta_scale": 0.25, "ladder_num_climbs": 8,
                        "grader_max_concurrency": 32, "lambda_leak": 0.05, "lambda_len": 0.1,
                        "simple_total_attempts": 16, "wnorm_w_bar": 4.192,
                        "judge_batch_n": True, "student_batch_n": True,
                    },
                },
                "ray_kwargs": {"ray_init": {"runtime_env": {
                    "worker_process_setup_hook": "queue_metrics.install",
                    "env_vars": {"EDU_QUEUE_METRICS_DIR": str(d / "work/queue-metrics")},
                }}},
            }
            pin_kw = {k: v for k, v in kw.items() if k != "raytmp"}
            pcfg.pin_composed(cfg, **pin_kw)
            cfg["actor_rollout_ref"]["rollout"]["gpu_memory_utilization"] = 0.58
            with self.assertRaises(ValueError):
                pcfg.pin_composed(cfg, **pin_kw)

    def test_student_and_judge_command_builders(self):
        scmd = s4.build_student_cmd(
            Path("/py"), student_model=Path("/m/s"), student_name="stu",
            port=18971, access_cfg=Path("/a.json"), use_numactl=True,
        )
        self.assertEqual(scmd[:3], ["numactl", "--cpunodebind=0", "--membind=0"])
        self.assertIn("--enable-sleep-mode", scmd)
        self.assertIn("0.40", scmd)
        self.assertIn("256", scmd)

        jcmd = s4.build_judge_cmd(
            Path("/py"), judge_model=Path("/m/j"), port=18973, access_cfg=Path("/a.json"),
        )
        self.assertEqual(jcmd[jcmd.index("--tensor-parallel-size") + 1], "2")
        self.assertEqual(jcmd[jcmd.index("--gpu-memory-utilization") + 1], "0.90")
        self.assertEqual(jcmd[jcmd.index("--max-num-seqs") + 1], "256")

    def test_stage0_sleep_verify_helpers(self):
        snaps = {
            0: {"index": 0, "apps": ["pid1"], "used_mib": 40000, "util": 0},
            6: {"index": 6, "apps": [], "used_mib": 12, "util": 100},
        }
        self.assertEqual(s0.pick_single_free_gpu(snaps, snaps), 6)

        calls = []
        res = s0.run_sleep_wake_rounds(
            base_url="http://127.0.0.1:18981", model_name="stu", api_key="k", gpu_id=0, rounds=5,
            chat_fn=lambda *a, **kw: calls.append(kw["n"]) or ["ok"] * kw["n"],
            sleep_fn=lambda u, k: 1.5,
            wake_fn=lambda u, k: 2.0,
            gpu_mem_fn=lambda gid: 1200,
            mem_avail_fn=lambda: 1200000.0,
        )
        self.assertEqual(res["status"], "STAGE0_SLEEP_VERIFY_OK")
        self.assertEqual(res["calls"], 20)
        self.assertEqual(calls, [8, 1, 8, 1] * 5)
        with self.assertRaises(RuntimeError):
            s0.run_sleep_wake_rounds(
                base_url="http://127.0.0.1:18981", model_name="stu", api_key="k", gpu_id=0, rounds=1,
                chat_fn=lambda *a, **kw: ["ok"] * kw["n"],
                sleep_fn=lambda u, k: 1.5, wake_fn=lambda u, k: 2.0,
                gpu_mem_fn=lambda gid: 3000, mem_avail_fn=lambda: 1200000.0,
            )


if __name__ == "__main__":
    unittest.main()
