#!/usr/bin/env python3
"""Unit tests for T-072 Stage 2 Plan A safe offload script."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from training.pro5000_cleanup_t072 import offload_plan_a as op


def _write_file(path: str, content: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(content)


class TestOffloadPlanA(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.data_w = os.path.join(self.root, "data", "weights", "Qwen4-35B-A3B")
        self.data_c = os.path.join(self.root, "data", "shm_archive", "t035_ckpt")
        self.shm_dir = os.path.join(self.root, "shm")
        self.shm_w = os.path.join(self.shm_dir, "Qwen4-35B-A3B")
        self.shm_c = os.path.join(self.shm_dir, "t035_ckpt")
        self.run_dir = os.path.join(self.shm_dir, "out")
        os.makedirs(self.shm_dir, exist_ok=True)

        _write_file(os.path.join(self.data_w, "model-00001.safetensors"), b"weight_shard_1" * 100)
        _write_file(os.path.join(self.data_w, "config.json"), b'{"model":"qwen4"}')
        _write_file(os.path.join(self.data_c, "global_step_100", "actor.pt"), b"ckpt_bytes" * 200)

        # Simulate existing T-055 compat symlinks on /dev/shm pointing to /data
        os.symlink(self.data_w, self.shm_w)
        os.symlink(self.data_c, self.shm_c)

        self.specs = (
            op.OffloadSpec(
                label="Qwen4-35B-A3B",
                data_src=self.data_w,
                shm_dst=self.shm_w,
                shm_staging=os.path.join(self.shm_dir, ".t072_staging_Qwen4-35B-A3B"),
            ),
            op.OffloadSpec(
                label="t035_ckpt",
                data_src=self.data_c,
                shm_dst=self.shm_c,
                shm_staging=os.path.join(self.shm_dir, ".t072_staging_t035_ckpt"),
            ),
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_full_offload_replaces_symlinks_without_loop_and_verifies_sha256(self) -> None:
        rc = op.execute_offload(
            specs=self.specs,
            run_dir=self.run_dir,
            workers=2,
            dry_run=False,
            skip_system_cmds=True,
        )
        self.assertEqual(rc, 0)

        # /dev/shm targets are now REAL directories (not symlinks)
        self.assertTrue(os.path.isdir(self.shm_w) and not os.path.islink(self.shm_w))
        self.assertTrue(os.path.isdir(self.shm_c) and not os.path.islink(self.shm_c))

        # /data paths are now compat symlinks pointing to /dev/shm
        self.assertTrue(os.path.islink(self.data_w))
        self.assertEqual(os.readlink(self.data_w), self.shm_w)
        self.assertTrue(os.path.islink(self.data_c))
        self.assertEqual(os.readlink(self.data_c), self.shm_c)

        # Content readable through BOTH paths (no symlink loop)
        with open(os.path.join(self.data_w, "config.json"), "rb") as fh:
            self.assertEqual(fh.read(), b'{"model":"qwen4"}')
        with open(os.path.join(self.shm_c, "global_step_100", "actor.pt"), "rb") as fh:
            self.assertEqual(fh.read(), b"ckpt_bytes" * 200)

        # Receipt written
        with open(os.path.join(self.run_dir, "offload_receipt.json"), "r", encoding="utf-8") as fh:
            receipt = json.load(fh)
        self.assertEqual(receipt["status"], "OFFLOAD_DONE")
        self.assertEqual(receipt["total_files_verified"], 3)

    def test_refuses_if_destination_is_already_real_dir(self) -> None:
        os.unlink(self.shm_w)
        os.makedirs(self.shm_w, exist_ok=True)
        with self.assertRaises(RuntimeError):
            op.execute_offload(
                specs=self.specs,
                run_dir=self.run_dir,
                workers=1,
                dry_run=False,
                skip_system_cmds=True,
            )
        # Original /data dir completely untouched
        self.assertTrue(os.path.isdir(self.data_w) and not os.path.islink(self.data_w))

    def test_dry_run_touches_nothing(self) -> None:
        rc = op.execute_offload(
            specs=self.specs,
            run_dir=self.run_dir,
            workers=1,
            dry_run=True,
            skip_system_cmds=True,
        )
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.islink(self.shm_w))
        self.assertFalse(os.path.islink(self.data_w))


if __name__ == "__main__":
    unittest.main()
