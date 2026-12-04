#!/usr/bin/env python3
"""Unit tests for disk_inventory.py using synthetic directory trees."""

from __future__ import annotations

import ast
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from training.pro5000_cleanup import disk_inventory as di


def _write_bytes_file(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"x" * size)


class TestDiskInventory(unittest.TestCase):
    def test_script_has_no_deletion_operations(self) -> None:
        src_path = Path(di.__file__)
        source = src_path.read_text(encoding="utf-8")
        tree = ast.parse(source)

        forbidden_modules = {"shutil"}
        forbidden_attrs = {"remove", "unlink", "rmdir", "removedirs", "rmtree"}

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden_modules)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden_modules)
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, forbidden_attrs)

    def test_hardlist_always_keep_and_duplicates_user_decide(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bzhang = root / "bzhang"
            base = bzhang / "a_group_pro5000"
            shm = root / "shm" / "zhujie_a_group"
            cache = root / "home_cache"
            run_dir = base / "runs" / "t043_inventory_test"
            run_dir.mkdir(parents=True)

            # Hardlist #1: single copy models -> 留.
            _write_bytes_file(base / "models" / "Qwen3.6-27B" / "weights.bin", 1024)
            _write_bytes_file(base / "models" / "Llama-3.1-8B-Instruct" / "weights.bin", 1024)
            _write_bytes_file(base / "models" / "Qwen3.5-4B" / "weights.bin", 1024)
            # Duplicate model copies (Eduardo-27B in models and /dev/shm) -> 要用户定 (never 建议删).
            _write_bytes_file(base / "models" / "Eduardo-27B" / "weights.bin", 2048)
            _write_bytes_file(shm / "Eduardo-27B" / "weights.bin", 2048)

            # Hardlist #2: exports -> 留.
            _write_bytes_file(base / "runs" / "t017_agroup" / "exports" / "step_100" / "model.bin", 512)
            _write_bytes_file(base / "runs" / "t026_routeA" / "exports" / "step_100" / "model.bin", 512)
            _write_bytes_file(base / "runs" / "t035_routeA2" / "exports" / "step_100" / "model.bin", 512)

            # Hardlist #3: t026_archive + symlink, T-035 shm 30/35/100, T-036 LoRA -> 留.
            _write_bytes_file(shm / "t026_archive" / "global_step_100" / "ckpt.pt", 512)
            os.symlink(str(shm / "t026_archive"), str(base / "t026_archive_link"))
            _write_bytes_file(shm / "t035_a2" / "global_step_30" / "ckpt.pt", 512)
            _write_bytes_file(shm / "t035_a2" / "global_step_35" / "ckpt.pt", 512)
            _write_bytes_file(shm / "t035_a2" / "global_step_100" / "ckpt.pt", 512)
            _write_bytes_file(base / "runs" / "t036_raspec" / "lora_rank32" / "adapter.bin", 512)

            # Hardlist #4: data & ref_solutions -> 留.
            _write_bytes_file(base / "data" / "train.parquet", 256)
            _write_bytes_file(base / "data" / "val.parquet", 256)
            _write_bytes_file(base / "data" / "official_5d7529f0" / "eval.parquet", 256)
            _write_bytes_file(base / "data" / "t021_bundle" / "items.parquet", 256)

            # Hardlist #5 & #6: T-038, T-042 whole dirs, and records in closed tasks -> 留.
            _write_bytes_file(base / "runs" / "t038_headroom" / "big_artifact.bin", 4096)
            _write_bytes_file(base / "runs" / "t042_smoke_run2" / "selfsolve" / "ref_solutions.jsonl", 256)
            _write_bytes_file(base / "runs" / "t017_agroup" / "transcripts" / "conv.jsonl", 128)
            _write_bytes_file(base / "runs" / "t017_agroup" / "train.log", 128)

            # Deletable: closed task intermediate checkpoints + caches.
            _write_bytes_file(base / "runs" / "t017_agroup" / "checkpoints" / "global_step_50" / "optim.pt", 4096)
            _write_bytes_file(cache / "vllm" / "compiled.bin", 1024)
            _write_bytes_file(cache / "huggingface" / "hub" / "models--Qwen--Qwen3.6-27B" / "blob.bin", 1024)

            res = di.scan_inventory(
                bzhang_root=str(bzhang),
                base_dir=str(base),
                shm_root=str(shm),
                cache_roots=[str(cache)],
                timeout_per_dir=10.0,
                expand_threshold_bytes=100,
                own_run_dir=str(run_dir),
                now_epoch=time.time() + 48 * 3600,
            )
            by_path = {item["path"]: item for item in res["items"]}

            # Check single hardlist items are 留.
            self.assertEqual(by_path[str(base / "models" / "Qwen3.6-27B")]["category"], "留")
            self.assertEqual(by_path[str(base / "models" / "Llama-3.1-8B-Instruct")]["category"], "留")
            self.assertEqual(by_path[str(base / "models" / "Qwen3.5-4B")]["category"], "留")
            self.assertEqual(by_path[str(base / "runs" / "t017_agroup" / "exports")]["category"], "留")
            self.assertEqual(by_path[str(base / "runs" / "t026_routeA" / "exports")]["category"], "留")
            self.assertEqual(by_path[str(base / "runs" / "t035_routeA2" / "exports")]["category"], "留")
            self.assertEqual(by_path[str(shm / "t026_archive")]["category"], "留")
            self.assertEqual(by_path[str(base / "t026_archive_link")]["category"], "留")
            self.assertTrue(by_path[str(base / "t026_archive_link")]["is_symlink"])
            self.assertEqual(by_path[str(shm / "t035_a2" / "global_step_30")]["category"], "留")
            self.assertEqual(by_path[str(shm / "t035_a2" / "global_step_35")]["category"], "留")
            self.assertEqual(by_path[str(shm / "t035_a2" / "global_step_100")]["category"], "留")
            self.assertEqual(by_path[str(base / "runs" / "t036_raspec" / "lora_rank32")]["category"], "留")
            self.assertEqual(by_path[str(base / "data" / "train.parquet")]["category"], "留")
            self.assertEqual(by_path[str(base / "data" / "val.parquet")]["category"], "留")
            self.assertEqual(by_path[str(base / "data" / "official_5d7529f0")]["category"], "留")
            self.assertEqual(by_path[str(base / "data" / "t021_bundle")]["category"], "留")
            self.assertEqual(by_path[str(base / "runs" / "t038_headroom")]["category"], "留")
            self.assertEqual(by_path[str(base / "runs" / "t042_smoke_run2")]["category"], "留")
            self.assertEqual(by_path[str(base / "runs" / "t017_agroup" / "transcripts")]["category"], "留")

            # Duplicate copies of Eduardo-27B -> 要用户定 (never 建议删).
            self.assertEqual(by_path[str(base / "models" / "Eduardo-27B")]["category"], "要用户定")
            self.assertEqual(by_path[str(shm / "Eduardo-27B")]["category"], "要用户定")
            self.assertIn("重复副本", by_path[str(shm / "Eduardo-27B")]["reason"])

            # Deletable items -> 建议删.
            self.assertEqual(
                by_path[str(base / "runs" / "t017_agroup" / "checkpoints" / "global_step_50")]["category"],
                "建议删",
            )
            self.assertEqual(by_path[str(cache / "vllm")]["category"], "建议删")
            self.assertEqual(
                by_path[str(cache / "huggingface" / "hub" / "models--Qwen--Qwen3.6-27B")]["category"],
                "建议删",
            )

    def test_symlinks_are_not_followed_and_other_owners_are_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bzhang = root / "bzhang"
            base = bzhang / "a_group_pro5000"
            external = root / "external_huge"
            other_user_dir = bzhang / "other_user_dir"
            shm = root / "shm_missing"
            cache = root / "cache_missing"

            base.mkdir(parents=True)
            other_user_dir.mkdir(parents=True)
            _write_bytes_file(external / "big.bin", 100_000)
            _write_bytes_file(other_user_dir / "secret.bin", 50_000)
            _write_bytes_file(base / "own_file.bin", 1024)

            # Symlink inside base pointing to external_huge (100_000 bytes).
            os.symlink(str(external), str(base / "link_to_external"))

            real_lstat = os.lstat
            other_uid = os.getuid() + 9999

            def fake_lstat(path: str | bytes | os.PathLike[str], *args, **kwargs):
                st = real_lstat(path, *args, **kwargs)
                p_str = os.fspath(path)
                if "other_user_dir" in str(p_str):
                    # Return a stat_result copy with uid replaced by other_uid.
                    vals = list(st)
                    vals[4] = other_uid  # st_uid index is 4 in os.stat_result
                    return os.stat_result(vals)
                return st

            with mock.patch("os.lstat", side_effect=fake_lstat):
                res = di.scan_inventory(
                    bzhang_root=str(bzhang),
                    base_dir=str(base),
                    shm_root=str(shm),
                    cache_roots=[str(cache)],
                    current_uid=os.getuid(),
                )

            paths = {item["path"] for item in res["items"]}
            # Other user's directory must NEVER appear.
            self.assertFalse(any("other_user_dir" in p for p in paths))
            # Symlink appears with size 0 and target recorded; external size is NOT added.
            link_item = next(item for item in res["items"] if item["path"] == str(base / "link_to_external"))
            self.assertTrue(link_item["is_symlink"])
            self.assertEqual(link_item["symlink_target"], str(external))
            self.assertEqual(link_item["size_bytes"], 0)
            self.assertEqual(link_item["category"], "要用户定")
            self.assertLess(res["totals_bytes"]["self_total"], 50_000)

    def test_envs_not_split_and_timeout_downgrades_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bzhang = root / "bzhang"
            base = bzhang / "a_group_pro5000"
            shm = root / "shm_missing"
            cache = root / "cache_missing"

            _write_bytes_file(base / "envs" / "pro5000-fast" / "bin" / "python", 2048)
            _write_bytes_file(base / "envs" / "old-env" / "bin" / "python", 2048)
            _write_bytes_file(base / "runs" / "stage3_formal_20261121_144311" / "exports" / "step_100" / "m.bin", 2048)
            _write_bytes_file(base / "data" / "routeA_t026" / "train.jsonl", 2048)
            _write_bytes_file(base / "runs" / "t017_agroup" / "checkpoints" / "global_step_20" / "w.pt", 2048)

            # Force immediate timeout inside measure_subtree when walking global_step_20.
            orig_measure = di.measure_subtree

            def fake_measure(target_path: str, current_uid: int, timeout_sec: float = 30.0):
                alloc, app, to = orig_measure(target_path, current_uid, timeout_sec=timeout_sec)
                if "global_step_20" in target_path:
                    return alloc, app, True
                return alloc, app, to

            with mock.patch.object(di, "measure_subtree", side_effect=fake_measure):
                res = di.scan_inventory(
                    bzhang_root=str(bzhang),
                    base_dir=str(base),
                    shm_root=str(shm),
                    cache_roots=[str(cache)],
                    expand_threshold_bytes=100,
                )

            by_path = {item["path"]: item for item in res["items"]}
            self.assertIn(str(base / "envs" / "pro5000-fast"), by_path)
            self.assertEqual(by_path[str(base / "envs" / "pro5000-fast")]["category"], "留")
            self.assertEqual(by_path[str(base / "envs" / "old-env")]["category"], "要用户定")
            self.assertNotIn(str(base / "envs" / "pro5000-fast" / "bin"), by_path)
            self.assertEqual(by_path[str(base / "runs" / "stage3_formal_20261121_144311")]["category"], "留")
            self.assertEqual(by_path[str(base / "data" / "routeA_t026")]["category"], "留")

            gs20 = by_path[str(base / "runs" / "t017_agroup" / "checkpoints" / "global_step_20")]
            self.assertTrue(gs20["timed_out"])
            self.assertEqual(gs20["category"], "要用户定")


if __name__ == "__main__":
    unittest.main()
