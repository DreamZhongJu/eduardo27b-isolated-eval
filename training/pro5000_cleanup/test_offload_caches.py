#!/usr/bin/env python3
"""Unit tests for offload_caches.py using synthetic directory trees."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from training.pro5000_cleanup import offload_caches as oc


def _make_tree(base: Path, pairs_rel: list[str]) -> list[tuple[str, str]]:
    pairs = []
    for idx, src_abs in enumerate(pairs_rel):
        src = base / src_abs.lstrip("/")
        dst = base / "dev/shm/zhujie_a_group/data_offload" / src_abs.lstrip("/")
        src.mkdir(parents=True, exist_ok=True)
        (src / "sub").mkdir(exist_ok=True)
        (src / f"cache_{idx}.json").write_bytes(b"abc" * (idx + 1))
        (src / "sub" / "kernel.cubin").write_bytes(b"k" * 100)
        pairs.append((str(src), str(dst)))
    (base / "data").mkdir(parents=True, exist_ok=True)
    (base / "dev/shm").mkdir(parents=True, exist_ok=True)
    return pairs


class TestOffloadCaches(unittest.TestCase):
    def test_offload_happy_path_moves_and_creates_openable_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pairs = _make_tree(root, [s for s, _ in oc.OFFLOAD_PAIRS])
            run_dir = root / "run_out"

            with mock.patch.object(oc, "check_gpus_idle", return_value=(True, "ok")), mock.patch.object(
                oc, "check_no_running_user_procs", return_value=(True, "ok")
            ):
                rc, rep = oc.run_offload(
                    pairs=pairs,
                    shm_check_path=str(root / "dev/shm"),
                    data_check_path=str(root / "data"),
                    extra_headroom_bytes=0,
                    run_dir=str(run_dir),
                )

            self.assertEqual(rc, 0)
            self.assertEqual(rep["status"], "OFFLOAD_DONE")
            self.assertEqual(len(rep["moved"]), 6)
            for src, dst in pairs:
                self.assertTrue(os.path.islink(src))
                self.assertEqual(os.readlink(src), dst)
                self.assertTrue(os.path.isdir(dst))
                self.assertTrue(os.path.isfile(os.path.join(src, "sub", "kernel.cubin")))
            self.assertTrue((run_dir / "offload_receipt.json").is_file())

    def test_stops_if_weight_file_found_in_vllm_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pairs = _make_tree(root, [s for s, _ in oc.OFFLOAD_PAIRS])
            # Plant a .safetensors file inside the first vllm cache dir.
            vllm_src = Path(pairs[0][0])
            (vllm_src / "model.safetensors").write_bytes(b"weights")

            with mock.patch.object(oc, "check_gpus_idle", return_value=(True, "ok")), mock.patch.object(
                oc, "check_no_running_user_procs", return_value=(True, "ok")
            ):
                rc, rep = oc.run_offload(
                    pairs=pairs,
                    shm_check_path=str(root / "dev/shm"),
                    data_check_path=str(root / "data"),
                    extra_headroom_bytes=0,
                )

            self.assertNotEqual(rc, 0)
            self.assertEqual(rep["status"], "OFFLOAD_BLOCKED_WEIGHT_FOUND")
            # Nothing moved or deleted.
            for src, dst in pairs:
                self.assertFalse(os.path.islink(src))
                self.assertTrue(os.path.isdir(src))
                self.assertFalse(os.path.lexists(dst))

    def test_stops_if_busy_gpu_or_python_proc_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pairs = _make_tree(root, [s for s, _ in oc.OFFLOAD_PAIRS])

            with mock.patch.object(oc, "check_gpus_idle", return_value=(False, "GPU 0 busy")), mock.patch.object(
                oc, "check_no_running_user_procs", return_value=(True, "ok")
            ):
                rc, rep = oc.run_offload(
                    pairs=pairs,
                    shm_check_path=str(root / "dev/shm"),
                    data_check_path=str(root / "data"),
                    extra_headroom_bytes=0,
                )

            self.assertNotEqual(rc, 0)
            self.assertEqual(rep["status"], "OFFLOAD_BLOCKED_BUSY")
            for src, dst in pairs:
                self.assertFalse(os.path.lexists(dst))

    def test_stops_if_verify_mismatch_and_preserves_original(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pairs = _make_tree(root, [s for s, _ in oc.OFFLOAD_PAIRS])

            orig_count = oc.count_tree

            def mismatched_count(path: str):
                stats = orig_count(path)
                if "data_offload" in path:
                    return oc.TreeStats(
                        files=stats.files,
                        symlinks=stats.symlinks,
                        dirs=stats.dirs,
                        apparent_bytes=stats.apparent_bytes + 1,
                        alloc_bytes=stats.alloc_bytes,
                    )
                return stats

            with mock.patch.object(oc, "check_gpus_idle", return_value=(True, "ok")), mock.patch.object(
                oc, "check_no_running_user_procs", return_value=(True, "ok")
            ), mock.patch.object(oc, "count_tree", side_effect=mismatched_count):
                rc, rep = oc.run_offload(
                    pairs=pairs,
                    shm_check_path=str(root / "dev/shm"),
                    data_check_path=str(root / "data"),
                    extra_headroom_bytes=0,
                )

            self.assertNotEqual(rc, 0)
            self.assertEqual(rep["status"], "OFFLOAD_FAILED_VERIFY")
            # Original directory is NOT deleted; copied directory remains.
            self.assertFalse(os.path.islink(pairs[0][0]))
            self.assertTrue(os.path.isdir(pairs[0][0]))
            self.assertTrue(os.path.isdir(pairs[0][1]))


if __name__ == "__main__":
    unittest.main()
