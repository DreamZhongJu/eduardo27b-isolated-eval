#!/usr/bin/env python3
"""Unit tests for T-055 Stage 1 (shm_migrate.py copy)."""

from __future__ import annotations

import ast
import hashlib
import os
import stat
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import shm_migrate as sm


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TestShmMigrateStage1(unittest.TestCase):
    def test_hardcoded_list_order_and_exclusions(self) -> None:
        self.assertEqual(len(sm.MIGRATION_ITEMS), 9)
        names = [it.name for it in sm.MIGRATION_ITEMS]
        self.assertEqual(
            names,
            [
                "Qwen3.6-27B",
                "t026_archive",
                "t035_ckpt",
                "t036_a2_lora",
                "t036_ra_lora",
                "t052_work",
                "Qwen4-35B-A3B",
                "Eduardo-27b-3bbf17e",
                "Meta-Llama-3.1-8B-Instruct",
            ],
        )
        # Qwen3.6-27B (orig #7) must be first per Inbox #2
        self.assertEqual(sm.MIGRATION_ITEMS[0].orig_index, 7)
        self.assertEqual(sm.MIGRATION_ITEMS[0].order, 1)

        excluded = {"data_offload", "t053_work", "t036_a2_merged"}
        for it in sm.MIGRATION_ITEMS:
            self.assertNotIn(it.name, excluded)
            self.assertTrue(it.src.startswith("/dev/shm/zhujie_a_group/"))
            self.assertTrue(
                it.dst.startswith("/data/users/zhujie/bzhang/a_group_pro5000/weights/")
                or it.dst.startswith("/data/users/zhujie/bzhang/a_group_pro5000/shm_archive/")
            )
            self.assertNotIn("*", it.src)
            self.assertNotIn("*", it.dst)

    def test_embedded_reference_tables_integrity(self) -> None:
        self.assertEqual(len(sm.QWEN4_REF_SHA256), 55)
        self.assertEqual(sum(1 for _, _, is_lfs in sm.QWEN4_REF_SHA256.values() if is_lfs), 35)
        self.assertEqual(sum(sz for sz, _, _ in sm.QWEN4_REF_SHA256.values()), 113_675_734_287)

        self.assertEqual(len(sm.EDUARDO_27B_REF_SHA256), 9)
        self.assertEqual(sum(sz for sz, _ in sm.EDUARDO_27B_REF_SHA256.values()), 54_733_724_915)

    def test_cli_only_allows_copy_subcommand(self) -> None:
        parser = sm.build_parser()
        args = parser.parse_args(["copy", "--workers", "4"])
        self.assertEqual(args.command, "copy")
        self.assertEqual(args.workers, 4)

        for forbidden in ("switch", "cleanup"):
            with self.assertRaises(SystemExit):
                parser.parse_args([forbidden])

    def test_ast_no_delete_and_only_partial_rename(self) -> None:
        src_code = (SCRIPT_DIR / "shm_migrate.py").read_text(encoding="utf-8")
        tree = ast.parse(src_code)

        forbidden_calls = {"remove", "unlink", "rmdir", "removedirs", "rmtree", "move"}
        rename_funcs: list[str] = []
        symlink_funcs: list[str] = []

        class Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.current_fn = "<module>"

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                prev = self.current_fn
                self.current_fn = node.name
                self.generic_visit(node)
                self.current_fn = prev

            def visit_Call(self, node: ast.Call) -> None:
                name = ""
                owner = ""
                if isinstance(node.func, ast.Attribute):
                    name = node.func.attr
                    if isinstance(node.func.value, ast.Name):
                        owner = node.func.value.id
                elif isinstance(node.func, ast.Name):
                    name = node.func.id
                if name in forbidden_calls or (name == "replace" and owner in {"os", "Path"}):
                    raise AssertionError(f"Forbidden destructive call '{owner}.{name}' in {self.current_fn}")
                if name == "rename":
                    rename_funcs.append(self.current_fn)
                if name == "symlink":
                    symlink_funcs.append(self.current_fn)
                self.generic_visit(node)

        Visitor().visit(tree)
        self.assertEqual(rename_funcs, ["_finalize_partial_dir"])
        self.assertEqual(symlink_funcs, ["copy_one_item"])

    def test_parse_sha256_file_formats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sha256_27B.txt"
            h1 = _sha256(b"one")
            h2 = _sha256(b"two")
            h3 = _sha256(b"three")
            p.write_text(
                f"{h1}  ./config.json\n"
                f"{h2}  */dev/shm/zhujie_a_group/Qwen3.6-27B/sub/a.bin\n"
                f"{h3}  /data/users/zhujie/bzhang/a_group_pro5000/models/Qwen3.6-27B/tok.json\n",
                encoding="utf-8",
            )
            parsed = sm.parse_sha256_file(str(p), "Qwen3.6-27B")
            self.assertEqual(
                parsed,
                {
                    "config.json": h1,
                    "sub/a.bin": h2,
                    "tok.json": h3,
                },
            )

    def test_copy_success_excluded_siblings_untouched_and_rerun_skips(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shm = root / "shm_group"
            data = root / "data_base"
            run_dir = data / "runs" / "t055_test"
            shm.mkdir()
            data.mkdir()

            # Included item 1: Qwen3.6-27B with sha256_27B.txt
            q27_src = shm / "Qwen3.6-27B"
            (q27_src / "nested").mkdir(parents=True)
            cfg_bytes = b'{"model_type":"qwen"}\n'
            wt_bytes = b"\x01\x02\x03" * 4096
            (q27_src / "config.json").write_bytes(cfg_bytes)
            (q27_src / "nested" / "empty.bin").write_bytes(b"")
            (q27_src / "model.safetensors").write_bytes(wt_bytes)

            sha_file = data / "models" / "sha256_27B.txt"
            sha_file.parent.mkdir(parents=True)
            sha_file.write_text(
                f"{_sha256(cfg_bytes)}  config.json\n"
                f"{_sha256(wt_bytes)}  /dev/shm/zhujie_a_group/Qwen3.6-27B/model.safetensors\n",
                encoding="utf-8",
            )

            # Included item 2: t026_archive with empty dir and regular file
            t026_src = shm / "t026_archive"
            (t026_src / "empty_subdir").mkdir(parents=True)
            (t026_src / "ckpt.bin").write_bytes(b"checkpoint-payload")

            # Excluded siblings that MUST NOT be touched
            for excl in ("data_offload", "t053_work", "t036_a2_merged"):
                edir = shm / excl
                edir.mkdir()
                (edir / "keep.txt").write_text(f"excl:{excl}", encoding="utf-8")

            items = (
                sm.MigrationItem(
                    order=1,
                    orig_index=7,
                    name="Qwen3.6-27B",
                    src=str(q27_src),
                    dst=str(data / "weights" / "Qwen3.6-27B"),
                    ref_kind="file",
                    ref_path=str(sha_file),
                    ref_label="sha256_27B.txt",
                ),
                sm.MigrationItem(
                    order=2,
                    orig_index=1,
                    name="t026_archive",
                    src=str(t026_src),
                    dst=str(data / "shm_archive" / "t026_archive"),
                    ref_kind="none",
                    ref_path=None,
                    ref_label="none",
                ),
            )

            rc, summary = sm.run_copy(
                items=items,
                run_dir=str(run_dir),
                src_prefix=str(shm),
                data_mount=str(data),
                shm_mount=str(shm),
                min_free_bytes=0,
                workers=2,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(summary["status"], "STAGE1_COPY_VERIFIED")
            self.assertEqual(summary["items_verified"], 2)
            self.assertEqual(summary["failures"], 0)
            self.assertEqual(summary["qwen27b"]["status"], "VERIFIED")
            self.assertEqual(summary["qwen27b"]["ref_status"], "MATCH(2/2)")
            self.assertTrue((data / "weights" / "Qwen3.6-27B" / "model.safetensors").is_file())
            self.assertTrue((data / "shm_archive" / "t026_archive" / "empty_subdir").is_dir())
            self.assertFalse((data / "weights" / "Qwen3.6-27B.partial").exists())

            # Excluded siblings must not appear in destination and must still exist in source
            for excl in ("data_offload", "t053_work", "t036_a2_merged"):
                self.assertTrue((shm / excl / "keep.txt").is_file())
                self.assertFalse((data / "weights" / excl).exists())
                self.assertFalse((data / "shm_archive" / excl).exists())

            # Permissions check: run_dir 0700, manifests & summary 0600
            self.assertEqual(stat.S_IMODE(os.lstat(run_dir).st_mode), 0o700)
            self.assertEqual(
                stat.S_IMODE(os.lstat(run_dir / "stage1_summary.json").st_mode), 0o600
            )
            self.assertEqual(
                stat.S_IMODE(os.lstat(run_dir / "manifests" / "Qwen3.6-27B.json").st_mode), 0o600
            )
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                self.assertGreater(summary["items"][0]["fadvise_ok_files"], 0)

            # Rerun with verified manifests -> skip all cleanly
            rc2, summary2 = sm.run_copy(
                items=items,
                run_dir=str(run_dir),
                src_prefix=str(shm),
                data_mount=str(data),
                shm_mount=str(shm),
                min_free_bytes=0,
                workers=2,
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(summary2["items_skipped"], 2)
            self.assertEqual(summary2["items_verified"], 0)

    def test_symlinks_not_followed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shm = root / "shm_group"
            data = root / "data_base"
            outside = root / "outside_secret"
            run_dir = data / "runs" / "t055_sym"
            shm.mkdir()
            data.mkdir()
            outside.mkdir()
            (outside / "huge_secret.bin").write_bytes(b"X" * 100_000)

            # Case A: source root itself is a symlink -> must fail closed
            real_target = root / "real_dir"
            real_target.mkdir()
            sym_root = shm / "sym_item"
            os.symlink(str(real_target), str(sym_root))

            item_sym_root = sm.MigrationItem(
                order=1,
                orig_index=1,
                name="sym_item",
                src=str(sym_root),
                dst=str(data / "shm_archive" / "sym_item"),
                ref_kind="none",
                ref_path=None,
                ref_label="none",
            )
            rc_a, sum_a = sm.run_copy(
                items=(item_sym_root,),
                run_dir=str(run_dir),
                src_prefix=str(shm),
                data_mount=str(data),
                shm_mount=str(shm),
                min_free_bytes=0,
                workers=1,
            )
            self.assertEqual(rc_a, 2)
            self.assertEqual(sum_a["status"], "FAILED_SRC_CHECK")
            self.assertFalse((data / "shm_archive" / "sym_item").exists())

            # Case B: internal symlinks (to outside dir & broken target) are NOT followed
            src_b = shm / "real_with_links"
            src_b.mkdir()
            (src_b / "real.txt").write_bytes(b"hello")
            os.symlink(str(outside), str(src_b / "link_to_outside"))
            os.symlink("/nonexistent/dangling/target", str(src_b / "dangling_link"))

            item_b = sm.MigrationItem(
                order=1,
                orig_index=1,
                name="real_with_links",
                src=str(src_b),
                dst=str(data / "shm_archive" / "real_with_links"),
                ref_kind="none",
                ref_path=None,
                ref_label="none",
            )
            rc_b, sum_b = sm.run_copy(
                items=(item_b,),
                run_dir=str(run_dir),
                src_prefix=str(shm),
                data_mount=str(data),
                shm_mount=str(shm),
                min_free_bytes=0,
                workers=1,
            )
            self.assertEqual(rc_b, 0)
            self.assertEqual(sum_b["total_files"], 1)
            self.assertEqual(sum_b["total_bytes"], 5)
            self.assertEqual(sum_b["total_symlinks"], 2)
            dst_b = data / "shm_archive" / "real_with_links"
            self.assertTrue(os.path.islink(dst_b / "link_to_outside"))
            self.assertEqual(os.readlink(dst_b / "link_to_outside"), str(outside))
            self.assertTrue(os.path.islink(dst_b / "dangling_link"))
            self.assertEqual(os.readlink(dst_b / "dangling_link"), "/nonexistent/dangling/target")

    def test_data_floor_stops_at_breaching_item(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shm = root / "shm_group"
            data = root / "data_base"
            run_dir = data / "runs" / "t055_floor"
            shm.mkdir()
            data.mkdir()

            s1 = shm / "small_ok"
            s2 = shm / "too_big"
            s3 = shm / "after_big"
            s1.mkdir()
            s2.mkdir()
            s3.mkdir()
            (s1 / "a.bin").write_bytes(b"A" * 100)
            (s2 / "b.bin").write_bytes(b"B" * 50_000)
            (s3 / "c.bin").write_bytes(b"C" * 100)

            # Deterministic mocked avail bytes (avoids shared NFS free-space jitter).
            # avail = 20_000, floor = 10_000 -> s1 (100B) passes, s2 (50_000B) breaches floor.
            floor = 10_000

            items = (
                sm.MigrationItem(1, 1, "small_ok", str(s1), str(data / "shm_archive" / "small_ok"), "none", None, "none"),
                sm.MigrationItem(2, 2, "too_big", str(s2), str(data / "shm_archive" / "too_big"), "none", None, "none"),
                sm.MigrationItem(3, 3, "after_big", str(s3), str(data / "shm_archive" / "after_big"), "none", None, "none"),
            )
            with mock.patch.object(sm, "get_avail_bytes", return_value=20_000):
                rc, summary = sm.run_copy(
                    items=items,
                    run_dir=str(run_dir),
                    src_prefix=str(shm),
                    data_mount=str(data),
                    shm_mount=str(shm),
                    min_free_bytes=floor,
                    workers=1,
                )
            self.assertEqual(rc, 3)
            self.assertEqual(summary["status"], "STOPPED_DATA_FLOOR")
            self.assertEqual(summary["items_verified"], 1)
            self.assertEqual(summary["items_processed"], 2)
            self.assertTrue((data / "shm_archive" / "small_ok").is_dir())
            self.assertFalse((data / "shm_archive" / "too_big").exists())
            self.assertFalse((data / "shm_archive" / "too_big.partial").exists())
            self.assertFalse((data / "shm_archive" / "after_big").exists())

    def test_existing_dest_without_manifest_stops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shm = root / "shm_group"
            data = root / "data_base"
            run_dir = data / "runs" / "t055_exist"
            shm.mkdir()
            (shm / "item1").mkdir()
            (shm / "item1" / "f.bin").write_bytes(b"abc")
            dst = data / "shm_archive" / "item1"
            dst.mkdir(parents=True)
            (dst / "preexisting.txt").write_text("keep", encoding="utf-8")

            item = sm.MigrationItem(1, 1, "item1", str(shm / "item1"), str(dst), "none", None, "none")
            rc, summary = sm.run_copy(
                items=(item,),
                run_dir=str(run_dir),
                src_prefix=str(shm),
                data_mount=str(data),
                shm_mount=str(shm),
                min_free_bytes=0,
                workers=1,
            )
            self.assertEqual(rc, 2)
            self.assertEqual(summary["status"], "STOPPED_DEST_EXISTS")
            self.assertTrue((dst / "preexisting.txt").is_file())
            self.assertFalse((dst / "f.bin").exists())

    def test_existing_partial_stops_without_deleting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shm = root / "shm_group"
            data = root / "data_base"
            run_dir = data / "runs" / "t055_partial"
            shm.mkdir()
            (shm / "item1").mkdir()
            (shm / "item1" / "f.bin").write_bytes(b"abc")
            partial = data / "shm_archive" / "item1.partial"
            partial.mkdir(parents=True)
            (partial / "leftover").write_bytes(b"do-not-delete")

            item = sm.MigrationItem(
                1, 1, "item1", str(shm / "item1"), str(data / "shm_archive" / "item1"), "none", None, "none"
            )
            rc, summary = sm.run_copy(
                items=(item,),
                run_dir=str(run_dir),
                src_prefix=str(shm),
                data_mount=str(data),
                shm_mount=str(shm),
                min_free_bytes=0,
                workers=1,
            )
            self.assertEqual(rc, 2)
            self.assertEqual(summary["status"], "STOPPED_PARTIAL_EXISTS")
            self.assertTrue((partial / "leftover").is_file())
            self.assertFalse((data / "shm_archive" / "item1").exists())

    def test_hash_mismatch_fails_item_and_blocks_rename(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shm = root / "shm_group"
            data = root / "data_base"
            run_dir = data / "runs" / "t055_tamper"
            shm.mkdir()
            (shm / "item1").mkdir()
            (shm / "item1" / "good.bin").write_bytes(b"good-bytes")
            (shm / "item1" / "corrupt.bin").write_bytes(b"original-bytes")
            (shm / "item2").mkdir()
            (shm / "item2" / "next.bin").write_bytes(b"next")

            def tamper_one(relpath: str, dst_path: str) -> None:
                if relpath == "corrupt.bin":
                    Path(dst_path).write_bytes(b"CORRUPTEDbytes")

            items = (
                sm.MigrationItem(1, 1, "item1", str(shm / "item1"), str(data / "shm_archive" / "item1"), "none", None, "none"),
                sm.MigrationItem(2, 2, "item2", str(shm / "item2"), str(data / "shm_archive" / "item2"), "none", None, "none"),
            )
            rc, summary = sm.run_copy(
                items=items,
                run_dir=str(run_dir),
                src_prefix=str(shm),
                data_mount=str(data),
                shm_mount=str(shm),
                min_free_bytes=0,
                workers=1,
                post_copy_hook=tamper_one,
            )
            self.assertEqual(rc, 2)
            self.assertEqual(summary["status"], "FAILED_HASH_VERIFY")
            self.assertEqual(summary["items_processed"], 1)
            self.assertFalse((data / "shm_archive" / "item1").exists())
            self.assertTrue((data / "shm_archive" / "item1.partial").is_dir())
            self.assertFalse((data / "shm_archive" / "item2").exists())

    def test_ref_hash_mismatch_fails_and_blocks_rename(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shm = root / "shm_group"
            data = root / "data_base"
            run_dir = data / "runs" / "t055_refbad"
            shm.mkdir()
            q27 = shm / "Qwen3.6-27B"
            q27.mkdir()
            (q27 / "config.json").write_bytes(b"{}")

            bad_sha = data / "models" / "sha256_27B.txt"
            bad_sha.parent.mkdir(parents=True)
            bad_sha.write_text(f"{'0' * 64}  config.json\n", encoding="utf-8")

            item = sm.MigrationItem(
                1, 7, "Qwen3.6-27B", str(q27), str(data / "weights" / "Qwen3.6-27B"),
                "file", str(bad_sha), "sha256_27B.txt"
            )
            rc, summary = sm.run_copy(
                items=(item,),
                run_dir=str(run_dir),
                src_prefix=str(shm),
                data_mount=str(data),
                shm_mount=str(shm),
                min_free_bytes=0,
                workers=1,
            )
            self.assertEqual(rc, 2)
            self.assertEqual(summary["status"], "FAILED_REF_HASH")
            self.assertFalse((data / "weights" / "Qwen3.6-27B").exists())
            self.assertTrue((data / "weights" / "Qwen3.6-27B.partial").is_dir())

    def test_src_prefix_uid_and_workers_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shm = root / "shm_group"
            other = root / "other_dir"
            shm.mkdir()
            other.mkdir()

            ok, reason = sm.validate_source_root(str(other), str(shm), os.getuid())
            self.assertFalse(ok)
            self.assertIn("SRC_OUTSIDE_PREFIX", reason)

            sub = shm / "x"
            sub.mkdir()
            ok2, reason2 = sm.validate_source_root(str(sub), str(shm), os.getuid() + 99999)
            self.assertFalse(ok2)
            self.assertIn("SRC_UID_MISMATCH", reason2)

            with self.assertRaises(ValueError):
                sm.run_copy(items=(), run_dir=str(root / "r"), workers=5)
            with self.assertRaises(ValueError):
                sm.run_copy(items=(), run_dir=str(root / "r"), workers=0)


if __name__ == "__main__":
    unittest.main()
