"""CPU-only tests for blind_zh.py: real HTTP against a fake Qwen4 server, then scripted labelling."""
import io
import json
import os
import re
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

try:
    from training.t083_diagnostic import blind_zh as bz
except ImportError:
    import blind_zh as bz

class Server(HTTPServer):
    request_queue_size = 128


SEEN = []
MODE = {"drop_numbers": False, "fail_first": set(), "always_fail": False, "never": None}


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body)
        text = re.search(r"<text>\n(.*)\n</text>", body["messages"][1]["content"], re.S).group(1)
        if MODE["always_fail"] or text == MODE["never"] or text in MODE["fail_first"]:
            MODE["fail_first"].discard(text)
            self.send_error(500)
            return
        zh = "译文：" + re.sub(r"[A-Za-z]+", "字", text)
        if MODE["drop_numbers"] and "IMPORTANT" not in body["messages"][0]["content"]:
            zh = re.sub(r"\d", "", zh)
        out = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": zh}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def sheet(n=60):
    rows = []
    for i in range(n):
        reply = "" if i == 3 else "Please recheck the sign in step %d." % i
        rows.append({
            "blind_item_id": "cal_%03d" % (i + 1), "problem_text": "Solve the equation 2x = %d." % (i % 40),
            "visible_pre_fork_turns": [{"role": "student", "content": "I think the answer is %d" % i},
                                       {"role": "teacher", "content": "Why do you think so?"}],
            "teacher_visible_reply": reply,
            "teacher_visible_reply_display": reply or "（真正空回复，无可见文字也无结束标志）",
            "has_eoc": i == 5, "human_action": "", "human_note": "",
        })
    return rows


class BlindZh(unittest.TestCase):
    def setUp(self):
        self.srv = Server(("127.0.0.1", 0), Fake)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = "http://127.0.0.1:%d/v1" % self.srv.server_port
        self.td = tempfile.TemporaryDirectory()
        self.d = Path(self.td.name)
        bz.save(self.d / bz.SHEET, sheet())
        self.original = (self.d / bz.SHEET).read_bytes()
        SEEN.clear()
        MODE.update(drop_numbers=False, fail_first=set(), always_fail=False, never=None)

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.td.cleanup()

    def run_cli(self, *argv, answers=None):
        buf = io.StringIO()
        with redirect_stdout(buf), mock.patch("builtins.input", side_effect=answers or [EOFError]):
            rc = bz.main(list(argv))
        return rc, buf.getvalue()

    def translate(self):
        return self.run_cli("translate", "--full-dir", str(self.d), "--api-base", self.base)

    def test_translate_covers_all_without_key(self):
        MODE["fail_first"] = {"Why do you think so?"}
        rc, out = self.translate()  # the sealed key does not exist here, so opening it would fail
        self.assertEqual(rc, 0, out)
        self.assertIn("items_flagged: 0", out)
        self.assertIn("failures: 1", out)
        z = bz.load(self.d / bz.SHEET_ZH)
        self.assertEqual(len(z), 60)
        self.assertIn("空回复", z[3]["teacher_visible_reply_display_zh"])
        self.assertIn("结束标志", z[5]["teacher_visible_reply_display_zh"])
        self.assertEqual(os.stat(str(self.d / bz.SHEET_ZH)).st_mode & 0o777, 0o600)
        self.assertEqual((self.d / bz.SHEET).read_bytes(), self.original)
        self.assertNotIn("recheck", out)
        self.assertEqual(SEEN[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(SEEN[0]["temperature"], 0.0)

    def test_number_loss_is_retried_then_flagged(self):
        MODE["drop_numbers"] = True
        rc, out = self.translate()
        self.assertEqual(rc, 0)
        self.assertIn("items_flagged: 0", out)  # fixed by the retry prompt
        self.assertEqual(bz.problems_in("Find 3 and 5 now", "求 3"), ["number_mismatch"])
        self.assertEqual(bz.problems_in("Please check this step", "Please check"), ["not_chinese"])

    def test_total_failure_writes_nothing(self):
        MODE["always_fail"] = True
        rc, out = self.translate()
        self.assertEqual(rc, 2)
        self.assertIn("status: FAILED", out)
        self.assertFalse((self.d / bz.SHEET_ZH).exists())

    def test_one_stuck_text_keeps_english_and_flag(self):
        MODE["never"] = "Please recheck the sign in step 7."
        rc, out = self.translate()
        self.assertEqual(rc, 0, out)
        self.assertIn("untranslated_texts: 1", out)
        z = bz.load(self.d / bz.SHEET_ZH)
        self.assertEqual(z[7]["teacher_visible_reply_display_zh"], MODE["never"])
        self.assertEqual([i for i, r in enumerate(z) if r["translation_flags"]], [7])

    def test_label_resume_back_english_and_score_gate(self):
        lab = ("label", "--full-dir", str(self.d), "--kit-code", "/nonexistent")
        self.assertEqual(self.run_cli(*lab)[0], 2)  # no translation yet
        self.translate()
        with mock.patch.object(bz.subprocess, "call", return_value=0) as call:
            rc, out = self.run_cli(*lab, answers=["", "9", "e", "e", "1", "2", "b", "4", "q"])
            self.assertEqual(rc, 9)
            self.assertIn("盲标规则", out)
            self.assertIn("完全空的选 7；只有结束标志的选 6", out)
            self.assertIn("Please recheck the sign in step 0.", out)
            self.assertNotIn("Please recheck the sign in step 1.", out)
            rows = bz.load(self.d / bz.LABELED)
            self.assertEqual([r["human_action"] for r in rows[:3]], ["calc_check", "advance_derivation", ""])
            self.assertEqual(self.run_cli(*lab, answers=["7"] * 58 + ["q"])[0], 9)
            call.assert_not_called()
            self.assertEqual(self.run_cli(*lab, answers=["b", "5", ""])[0], 0)
            call.assert_called_once()
            (self.d / bz.REPORT).write_text("{}", encoding="utf-8")
            self.assertEqual(self.run_cli(*lab, answers=["b", "1", ""])[0], 3)
            call.assert_called_once()
        rows = bz.load(self.d / bz.LABELED)
        self.assertEqual(rows[-1]["human_action"], "consolidate")
        self.assertTrue(all(r["label_view"] == "zh_qwen4" for r in rows))
        self.assertEqual((self.d / bz.SHEET).read_bytes(), self.original)


if __name__ == "__main__":
    unittest.main()
