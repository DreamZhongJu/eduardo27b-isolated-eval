#!/usr/bin/env python3
"""Unit tests for T-072 read-only disk_inventory.py on synthetic directory trees."""

from __future__ import annotations

import ast
import json
import os
import re
import tempfile
import time
import unittest
from unittest import mock

from training.pro5000_cleanup_t072 import disk_inventory as di


def _write_bytes(path: str, size: int, mtime: float) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"x" * size)
    os.utime(path, (mtime, mtime))


def _set_tree_mtime(root: str, mtime: float) -> None:
    for cur, dirs, files in os.walk(root, topdown=False):
        for fn in files:
            p = os.path.join(cur, fn)
            if not os.path.islink(p):
                os.utime(p, (mtime, mtime))
        for dn in dirs:
            p = os.path.join(cur, dn)
            if not os.path.islink(p):
                os.utime(p, (mtime, mtime))
    if not os.path.islink(root):
        os.utime(root, (mtime, mtime))


class TestDiskInventoryT072(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.home = os.path.join(self.root, "zhujie")
        self.base = os.path.join(self.home, "bzhang", "a_group_pro5000")
        self.shm = os.path.join(self.root, "shm", "zhujie_a_group")
        self.run_dir = os.path.join(self.shm, "t072_inventory_test")
        os.makedirs(self.base, exist_ok=True)
        os.makedirs(self.shm, exist_ok=True)
        os.makedirs(self.run_dir, exist_ok=True)

        self.now_ts = time.time()
        self.old_ts = self.now_ts - 20 * 86400  # 20 days ago
        self.recent_ts = self.now_ts - 2 * 86400  # 2 days ago

        # Build a synthetic git index
        self.git_index_path = os.path.join(self.root, "cu04_git_index.json")
        with open(self.git_index_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "commits": [
                        "0e09cf9c6be76ec1851b6e4c58400a8301b96e4c",
                        "4a7fc06b11111111111111111111111111111111",
                    ],
                    "kit_zips": {
                        "pro5000-cleanup-t043-kit-v1.zip": {
                            "filename": "pro5000-cleanup-t043-kit-v1.zip",
                            "commit": "0e09cf9c6be76ec1851b6e4c58400a8301b96e4c",
                            "commit_short": "0e09cf9c",
                            "branch": "origin/feature/pro5000-cleanup-t043-20261204",
                            "git_path": "training/pro5000_cleanup/pro5000-cleanup-t043-kit-v1.zip",
                        },
                        "pro5000-cleanup-t043-kit-v1": {
                            "filename": "pro5000-cleanup-t043-kit-v1.zip",
                            "commit": "0e09cf9c6be76ec1851b6e4c58400a8301b96e4c",
                            "commit_short": "0e09cf9c",
                            "branch": "origin/feature/pro5000-cleanup-t043-20261204",
                            "git_path": "training/pro5000_cleanup/pro5000-cleanup-t043-kit-v1.zip",
                        },
                    },
                    "branch_tips": {},
                },
                fh,
            )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run_inventory(self) -> dict:
        rc = di.main(
            [
                "--home-root",
                self.home,
                "--base",
                self.base,
                "--shm-root",
                self.shm,
                "--run-dir",
                self.run_dir,
                "--git-index",
                self.git_index_path,
                "--skip-system-cmds",
                "--now-ts",
                str(self.now_ts),
                "--expand-run-threshold-mb",
                "0.001",
            ]
        )
        self.assertEqual(rc, 0)
        with open(os.path.join(self.run_dir, "inventory.json"), "r", encoding="utf-8") as fh:
            return json.load(fh)

    def test_hardlist_always_kept_and_duplicates_flagged(self) -> None:
        # Hardlist weights, exports, data, records, envs, T-055
        _write_bytes(os.path.join(self.base, "weights", "Qwen3.6-27B", "model.bin"), 4096, self.old_ts)
        _write_bytes(os.path.join(self.base, "weights", "Eduardo-27b-3bbf17e", "model.bin"), 4096, self.old_ts)
        # Duplicate copy of Qwen4-35B-A3B in two non-cache locations
        _write_bytes(os.path.join(self.base, "weights", "Qwen4-35B-A3B", "w.bin"), 4096, self.old_ts)
        _write_bytes(os.path.join(self.shm, "Qwen4-35B-A3B", "w.bin"), 4096, self.old_ts)
        # Hardlist exports & checkpoints
        _write_bytes(
            os.path.join(self.base, "runs", "t053_cs_bsp_27b_v1", "sft_best_adapter_backup", "adapter.bin"),
            2048,
            self.old_ts,
        )
        _write_bytes(os.path.join(self.base, "shm_archive", "t026_archive", "ckpt.bin"), 2048, self.old_ts)
        _write_bytes(os.path.join(self.base, "shm_archive", "t035_ckpt", "ckpt.bin"), 2048, self.old_ts)
        _write_bytes(os.path.join(self.base, "shm_archive", "t036_a2_lora", "lora.bin"), 2048, self.old_ts)
        _write_bytes(os.path.join(self.base, "shm_archive", "t052_work", "ckpt.bin"), 2048, self.old_ts)
        _write_bytes(os.path.join(self.base, "runs", "t055_shm_return_v1", "restore_shm_links.sh"), 512, self.old_ts)
        _write_bytes(os.path.join(self.base, "runs", "t056_test500_cs_bsp_27b_v1", "summary.json"), 512, self.old_ts)
        _write_bytes(os.path.join(self.base, "data", "author494_eval", "test.parquet"), 1024, self.old_ts)
        _write_bytes(os.path.join(self.base, "envs", "pro5000-fast", "bin", "python"), 1024, self.old_ts)
        _write_bytes(os.path.join(self.base, "envs", "vllm-qwen4", "bin", "python"), 1024, self.old_ts)
        _write_bytes(os.path.join(self.base, "envs", "extra-old-env", "bin", "python"), 1024, self.old_ts)
        _write_bytes(os.path.join(self.home, "miniconda3", "bin", "conda"), 1024, self.old_ts)
        _set_tree_mtime(self.home, self.old_ts)
        _set_tree_mtime(self.shm, self.old_ts)

        data = self._run_inventory()
        by_path = {i["path"]: i for i in data["items"]}

        self.assertEqual(by_path[os.path.join(self.base, "weights", "Qwen3.6-27B")]["category"], "留")
        self.assertEqual(by_path[os.path.join(self.base, "weights", "Eduardo-27b-3bbf17e")]["category"], "留")
        self.assertEqual(by_path[os.path.join(self.base, "runs", "t053_cs_bsp_27b_v1")]["category"], "留")
        self.assertEqual(by_path[os.path.join(self.base, "runs", "t055_shm_return_v1")]["category"], "留")
        self.assertEqual(by_path[os.path.join(self.base, "runs", "t056_test500_cs_bsp_27b_v1")]["category"], "留")
        self.assertEqual(by_path[os.path.join(self.base, "shm_archive", "t026_archive")]["category"], "留")
        self.assertEqual(by_path[os.path.join(self.base, "data")]["category"], "留")
        self.assertEqual(by_path[os.path.join(self.base, "envs", "pro5000-fast")]["category"], "留")
        self.assertEqual(by_path[os.path.join(self.base, "envs", "vllm-qwen4")]["category"], "留")
        self.assertEqual(by_path[os.path.join(self.base, "envs", "extra-old-env")]["category"], "要用户定")

        # Duplicate Qwen4 copies must BOTH be 要用户定
        q4_data = by_path[os.path.join(self.base, "weights", "Qwen4-35B-A3B")]
        q4_shm = by_path[os.path.join(self.shm, "Qwen4-35B-A3B")]
        self.assertEqual(q4_data["category"], "要用户定")
        self.assertEqual(q4_shm["category"], "要用户定")
        self.assertIn("重复副本", q4_data["reason"])

    def test_recent_7d_and_active_tasks_kept_unexpanded(self) -> None:
        # Active T-065 even with old mtime -> kept & unexpanded
        t065_dir = os.path.join(self.base, "runs", "t065_explainer_rl_v1")
        _write_bytes(os.path.join(t065_dir, "checkpoints", "global_step_10", "w.pt"), 8192, self.old_ts)
        _set_tree_mtime(t065_dir, self.old_ts)

        # Closed task T-033 but written 2 days ago -> kept & unexpanded
        recent_run = os.path.join(self.base, "runs", "t033_recent_touch")
        _write_bytes(os.path.join(recent_run, "checkpoints", "global_step_5", "w.pt"), 8192, self.recent_ts)
        _set_tree_mtime(recent_run, self.recent_ts)

        # Old closed task T-033 (> 7 days) -> expanded, global_step_50 -> 建议删
        old_run = os.path.join(self.base, "runs", "t033_old_run")
        _write_bytes(os.path.join(old_run, "checkpoints", "global_step_50", "w.pt"), 8192, self.old_ts)
        _write_bytes(os.path.join(old_run, "summary.json"), 512, self.old_ts)
        _set_tree_mtime(old_run, self.old_ts)

        data = self._run_inventory()
        by_path = {i["path"]: i for i in data["items"]}

        # Active and recent dirs are NOT expanded (only top dir appears, no children)
        self.assertIn(t065_dir, by_path)
        self.assertEqual(by_path[t065_dir]["category"], "留")
        self.assertFalse(any(p.startswith(t065_dir + os.sep) for p in by_path))

        self.assertIn(recent_run, by_path)
        self.assertEqual(by_path[recent_run]["category"], "留")
        self.assertFalse(any(p.startswith(recent_run + os.sep) for p in by_path))

        # Old closed run IS expanded: global_step_50 -> 建议删, summary.json -> 留
        gs50 = os.path.join(old_run, "checkpoints", "global_step_50")
        self.assertEqual(by_path[gs50]["category"], "建议删")
        self.assertEqual(by_path[os.path.join(old_run, "summary.json")]["category"], "留")

    def test_symlinks_not_followed_and_targets_recorded(self) -> None:
        real_target = os.path.join(self.root, "external_big_dir")
        _write_bytes(os.path.join(real_target, "huge.bin"), 65536, self.old_ts)
        link_path = os.path.join(self.base, "models", "Qwen3.6-27B")
        os.makedirs(os.path.dirname(link_path), exist_ok=True)
        os.symlink(real_target, link_path)

        data = self._run_inventory()
        by_path = {i["path"]: i for i in data["items"]}
        self.assertIn(link_path, by_path)
        item = by_path[link_path]
        self.assertTrue(item["is_symlink"])
        self.assertEqual(item["symlink_target"], real_target)
        self.assertEqual(item["size_bytes"], 0)

    def test_other_users_dirs_excluded(self) -> None:
        mine = os.path.join(self.base, "cache", "triton")
        other = os.path.join(self.base, "cache", "other_user_dir")
        _write_bytes(os.path.join(mine, "a.bin"), 4096, self.old_ts)
        _write_bytes(os.path.join(other, "secret.bin"), 8192, self.old_ts)
        _set_tree_mtime(self.base, self.old_ts)

        real_lstat = os.lstat
        real_scandir = os.scandir
        other_norm = os.path.normpath(other)

        class FakeStat:
            def __init__(self, st: os.stat_result, uid: int) -> None:
                self._st = st
                self.st_uid = uid
                self.st_mode = st.st_mode
                self.st_mtime = st.st_mtime
                self.st_size = st.st_size
                self.st_blocks = getattr(st, "st_blocks", 0)

        class FakeEntry:
            def __init__(self, entry: os.DirEntry) -> None:
                self._entry = entry
                self.name = entry.name
                self.path = entry.path

            def stat(self, *, follow_symlinks: bool = True):
                st = self._entry.stat(follow_symlinks=follow_symlinks)
                if os.path.normpath(self.path) == other_norm:
                    return FakeStat(st, os.getuid() + 9999)
                return st

        class FakeScandirCtx:
            def __init__(self, path: str) -> None:
                self._ctx = real_scandir(path)

            def __enter__(self):
                return [FakeEntry(e) for e in self._ctx.__enter__()]

            def __exit__(self, *exc):
                return self._ctx.__exit__(*exc)

            def __iter__(self):
                return iter(self.__enter__())

        def fake_lstat(p: str):
            st = real_lstat(p)
            if os.path.normpath(p) == other_norm:
                return FakeStat(st, os.getuid() + 9999)
            return st

        with mock.patch.object(os, "scandir", side_effect=FakeScandirCtx), mock.patch.object(
            os, "lstat", side_effect=fake_lstat
        ):
            data = self._run_inventory()

        paths = {i["path"] for i in data["items"]}
        self.assertIn(mine, paths)
        self.assertNotIn(other_norm, paths)

    def test_kit_table_and_git_verification(self) -> None:
        # Verified closed-task kit zip -> 建议删
        z1 = os.path.join(self.base, "kits", "pro5000-cleanup-t043-kit-v1.zip")
        _write_bytes(z1, 4096, self.old_ts)
        # Verified closed-task unpacked kit dir -> 建议删
        u1 = os.path.join(self.base, "kits", "pro5000-cleanup-t043-kit-v1")
        _write_bytes(os.path.join(u1, "script.py"), 4096, self.old_ts)
        # Closed-task kit with unknown commit -> 要用户定
        u2 = os.path.join(self.base, "kits", "t043_unknown_custom_kit_v99")
        _write_bytes(os.path.join(u2, "script.py"), 4096, self.old_ts)
        # Active task kit -> 留
        z_act = os.path.join(self.base, "kits", "t070-kit-v7.zip")
        _write_bytes(z_act, 4096, self.old_ts)
        _set_tree_mtime(os.path.join(self.base, "kits"), self.old_ts)

        data = self._run_inventory()
        by_path = {i["path"]: i for i in data["items"]}

        self.assertEqual(by_path[z1]["category"], "建议删")
        self.assertTrue(by_path[z1]["rebuildable_from_git"])
        self.assertEqual(by_path[z1]["commit_sha"][:8], "0e09cf9c")

        self.assertEqual(by_path[u1]["category"], "建议删")
        self.assertTrue(by_path[u1]["rebuildable_from_git"])

        self.assertEqual(by_path[u2]["category"], "要用户定")
        self.assertFalse(by_path[u2]["rebuildable_from_git"])

        self.assertEqual(by_path[z_act]["category"], "留")

        kit_tasks = {r["task_id"]: r for r in data["kit_by_task"]}
        self.assertIn("T-043", kit_tasks)
        self.assertEqual(kit_tasks["T-043"]["count"], 3)
        self.assertEqual(kit_tasks["T-043"]["rebuildable_count"], 2)

    def test_no_deletion_operations_in_script(self) -> None:
        src_path = os.path.abspath(di.__file__)
        with open(src_path, "r", encoding="utf-8") as fh:
            src = fh.read()
        tree = ast.parse(src)
        forbidden_attrs = {"remove", "unlink", "rmdir", "removedirs", "rmtree"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                self.fail(f"Forbidden deletion attribute call found: {node.attr}")
            if isinstance(node, ast.Name) and node.id in forbidden_attrs:
                self.fail(f"Forbidden deletion name found: {node.id}")
        self.assertIsNone(re.search(r"""["']rm["']""", src))


if __name__ == "__main__":
    unittest.main()
