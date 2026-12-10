#!/usr/bin/env python3
"""Unit tests for T-055 Stage 1 (shm_migrate.py copy)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import stat
import struct
import subprocess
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


def _make_safetensors_bytes(tensor_name: str = "w", payload: bytes = b"\x00\x01\x02\x03") -> bytes:
    header = {
        "__metadata__": {"format": "pt"},
        tensor_name: {"dtype": "BF16", "shape": [len(payload) // 2], "data_offsets": [0, len(payload)]},
    }
    hdr_bytes = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload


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

    def test_cli_allows_copy_switch_cleanup_only(self) -> None:
        parser = sm.build_parser()
        args_copy = parser.parse_args(["copy", "--workers", "4"])
        self.assertEqual(args_copy.command, "copy")
        self.assertEqual(args_copy.workers, 4)

        args_switch = parser.parse_args(["switch"])
        self.assertEqual(args_switch.command, "switch")

        args_cleanup = parser.parse_args(["cleanup"])
        self.assertEqual(args_cleanup.command, "cleanup")

        with self.assertRaises(SystemExit):
            parser.parse_args(["destroy"])

    def test_ast_no_rmtree_and_strict_stage_isolation(self) -> None:
        src_code = (SCRIPT_DIR / "shm_migrate.py").read_text(encoding="utf-8")
        tree = ast.parse(src_code)

        # NEVER allow shutil.rmtree, os.removedirs, os.remove, shutil.move anywhere
        forbidden_calls = {"remove", "removedirs", "rmtree", "move"}
        rename_funcs: list[str] = []
        unlink_funcs: list[str] = []
        rmdir_funcs: list[str] = []
        replace_funcs: list[str] = []
        delete_tree_callers: list[str] = []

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
                if name in forbidden_calls:
                    raise AssertionError(f"Forbidden delete call '{owner}.{name}' in {self.current_fn}")
                if name == "unlink":
                    unlink_funcs.append(self.current_fn)
                if name == "rmdir":
                    rmdir_funcs.append(self.current_fn)
                if name == "replace" and owner in {"os", "Path"}:
                    replace_funcs.append(self.current_fn)
                if name == "rename":
                    rename_funcs.append(self.current_fn)
                if name == "_safe_delete_tree_nofollow":
                    delete_tree_callers.append(self.current_fn)
                self.generic_visit(node)

        Visitor().visit(tree)
        self.assertEqual(rename_funcs, ["_finalize_partial_dir", "_rename_shm_dir_to_old"])
        self.assertEqual(set(unlink_funcs), {"_unlink_verified_symlink", "_delete_dir_recursive"})
        self.assertEqual(rmdir_funcs, ["_delete_dir_recursive"])
        self.assertEqual(replace_funcs, ["_atomic_repoint_symlink"])
        # Stage 1 copy and Stage 2 switch NEVER call _safe_delete_tree_nofollow
        self.assertEqual(delete_tree_callers, ["run_cleanup"])

        # Hardcoded Stage 3 whitelist checks: exactly 10 literal .old_* paths, never t053_work
        self.assertEqual(len(sm.CLEANUP_OLD_TARGETS), 10)
        self.assertEqual(len(set(sm.CLEANUP_OLD_TARGETS)), 10)
        for p in sm.CLEANUP_OLD_TARGETS:
            self.assertTrue(p.startswith("/dev/shm/zhujie_a_group/.old_"))
            self.assertNotIn("*", p)
            self.assertNotIn("t053_work", p)
            self.assertNotIn("t036_a2_merged", p)
        self.assertEqual(len(sm.CACHE_OFFLOAD_PAIRS), 6)
        self.assertEqual(len(sm.MODELS_SYMLINKS), 2)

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


class TestShmMigrateStage2Switch(unittest.TestCase):
    def _build_stage1_completed_fixture(self, root: Path):
        shm = root / "shm_group"
        data = root / "data_base"
        run_dir = data / "runs" / "t055_s2"
        proc_dir = root / "fake_proc"
        shm.mkdir()
        data.mkdir()
        proc_dir.mkdir()

        # Synthetic weight dir: Qwen3.6-27B
        q27_src = shm / "Qwen3.6-27B"
        q27_src.mkdir()
        cfg_bytes = b'{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"]}\n'
        tcfg_bytes = b'{"tokenizer_class":"Qwen2TokenizerFast"}\n'
        tok_bytes = b'{"version":"1.0","model":{}}\n'
        st_bytes = _make_safetensors_bytes("layer.0.weight", b"\x11\x22\x33\x44\x55\x66\x77\x88")
        idx_bytes = b'{"metadata":{},"weight_map":{"layer.0.weight":"model-00001-of-00001.safetensors"}}\n'
        (q27_src / "config.json").write_bytes(cfg_bytes)
        (q27_src / "tokenizer_config.json").write_bytes(tcfg_bytes)
        (q27_src / "tokenizer.json").write_bytes(tok_bytes)
        (q27_src / "model-00001-of-00001.safetensors").write_bytes(st_bytes)
        (q27_src / "model.safetensors.index.json").write_bytes(idx_bytes)

        models_dir = data / "models"
        models_dir.mkdir()
        sha_file = models_dir / "sha256_27B.txt"
        sha_file.write_text(
            f"{_sha256(cfg_bytes)}  config.json\n"
            f"{_sha256(st_bytes)}  model-00001-of-00001.safetensors\n",
            encoding="utf-8",
        )
        # Existing $BASE/models/Qwen3.6-27B symlink pointing to /dev/shm
        os.symlink(str(q27_src), str(models_dir / "Qwen3.6-27B"))

        # Synthetic checkpoint dir: t026_archive
        t026_src = shm / "t026_archive"
        (t026_src / "global_step_100").mkdir(parents=True)
        (t026_src / "global_step_100" / "meta.json").write_bytes(b'{"step":100}\n')
        (t026_src / "global_step_100" / "adapter.safetensors").write_bytes(_make_safetensors_bytes("lora_a"))
        (t026_src / "global_step_100" / "latest.txt").write_bytes(b"100\n")

        # Synthetic data_offload & 2 cache symlinks
        data_offload = shm / "data_offload"
        off_c1 = data_offload / "cache" / "vllm"
        off_c2 = data_offload / "cache" / "triton"
        off_c1.mkdir(parents=True)
        off_c2.mkdir(parents=True)
        (off_c1 / "compiled.bin").write_bytes(b"cache1")
        (off_c2 / "kernel.bin").write_bytes(b"cache2")

        cache_root = data / "cache"
        cache_root.mkdir()
        orig_c1 = cache_root / "vllm"
        orig_c2 = cache_root / "triton"
        os.symlink(str(off_c1), str(orig_c1))
        os.symlink(str(off_c2), str(orig_c2))

        # Protected untouched dirs: t053_work and t036_a2_merged
        t053 = shm / "t053_work"
        t053.mkdir()
        (t053 / "cs_bsp_27b_sft_merged").write_bytes(b"precious-merged")
        t036m = shm / "t036_a2_merged"
        t036m.mkdir()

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
        models_links = ((str(models_dir / "Qwen3.6-27B"), str(q27_src), str(data / "weights" / "Qwen3.6-27B")),)
        cache_pairs = ((str(orig_c1), str(off_c1)), (str(orig_c2), str(off_c2)))
        protected = (str(t053), str(t036m))

        rc1, _ = sm.run_copy(
            items=items,
            run_dir=str(run_dir),
            src_prefix=str(shm),
            data_mount=str(data),
            shm_mount=str(shm),
            min_free_bytes=0,
            workers=1,
        )
        self.assertEqual(rc1, 0)
        return {
            "shm": shm,
            "data": data,
            "run_dir": run_dir,
            "proc_dir": proc_dir,
            "items": items,
            "models_links": models_links,
            "cache_pairs": cache_pairs,
            "data_offload_src": str(data_offload),
            "data_offload_old": str(shm / ".old_data_offload"),
            "protected": protected,
        }

    def test_switch_blocks_when_gpus_busy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = self._build_stage1_completed_fixture(Path(td))
            rc, summary = sm.run_switch(
                items=fx["items"],
                models_symlinks=fx["models_links"],
                cache_pairs=fx["cache_pairs"],
                data_offload_src=fx["data_offload_src"],
                data_offload_old=fx["data_offload_old"],
                protected_paths=fx["protected"],
                run_dir=str(fx["run_dir"]),
                src_prefix=str(fx["shm"]),
                data_mount=str(fx["data"]),
                shm_mount=str(fx["shm"]),
                proc_root=str(fx["proc_dir"]),
                gpu_check_fn=lambda: {"ok": False, "reason": "GPUS_BUSY:busy_gpus=1", "gpus": [], "compute_apps": []},
            )
            self.assertEqual(rc, 2)
            self.assertEqual(summary["status"], "STOPPED_GPUS_NOT_IDLE")
            self.assertFalse(os.path.islink(fx["items"][0].src))

    def test_switch_blocks_when_stage1_not_verified(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = self._build_stage1_completed_fixture(Path(td))
            empty_run = Path(td) / "no_stage1"
            rc, summary = sm.run_switch(
                items=fx["items"],
                models_symlinks=fx["models_links"],
                cache_pairs=fx["cache_pairs"],
                data_offload_src=fx["data_offload_src"],
                data_offload_old=fx["data_offload_old"],
                protected_paths=fx["protected"],
                run_dir=str(empty_run),
                src_prefix=str(fx["shm"]),
                data_mount=str(fx["data"]),
                shm_mount=str(fx["shm"]),
                proc_root=str(fx["proc_dir"]),
                gpu_check_fn=lambda: {"ok": True, "gpu_count": 8, "gpus": [], "compute_apps": []},
            )
            self.assertEqual(rc, 2)
            self.assertEqual(summary["status"], "STOPPED_STAGE1_NOT_VERIFIED")
            self.assertFalse(os.path.islink(fx["items"][0].src))

    def test_switch_blocks_when_open_process_in_fd_or_maps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = self._build_stage1_completed_fixture(Path(td))
            fake_pid = fx["proc_dir"] / "999991"
            (fake_pid / "fd").mkdir(parents=True)
            (fake_pid / "comm").write_text("python3\n", encoding="utf-8")
            os.symlink(
                str(Path(fx["items"][0].src) / "model-00001-of-00001.safetensors"),
                str(fake_pid / "fd" / "3"),
            )
            rc, summary = sm.run_switch(
                items=fx["items"],
                models_symlinks=fx["models_links"],
                cache_pairs=fx["cache_pairs"],
                data_offload_src=fx["data_offload_src"],
                data_offload_old=fx["data_offload_old"],
                protected_paths=fx["protected"],
                run_dir=str(fx["run_dir"]),
                src_prefix=str(fx["shm"]),
                data_mount=str(fx["data"]),
                shm_mount=str(fx["shm"]),
                proc_root=str(fx["proc_dir"]),
                gpu_check_fn=lambda: {"ok": True, "gpu_count": 8, "gpus": [], "compute_apps": []},
            )
            self.assertEqual(rc, 2)
            self.assertEqual(summary["status"], "STOPPED_OPEN_PROCESSES")
            self.assertEqual(summary["open_procs_count"], 1)
            self.assertFalse(os.path.islink(fx["items"][0].src))

            # Also verify /proc/<pid>/maps hit on data_offload blocks switch
            os.unlink(str(fake_pid / "fd" / "3"))
            (fake_pid / "maps").write_text(
                f"7f0000-7f1000 r--p 00000000 00:01 1234 {fx['data_offload_src']}/cache/vllm/compiled.bin\n",
                encoding="utf-8",
            )
            rc2, summary2 = sm.run_switch(
                items=fx["items"],
                models_symlinks=fx["models_links"],
                cache_pairs=fx["cache_pairs"],
                data_offload_src=fx["data_offload_src"],
                data_offload_old=fx["data_offload_old"],
                protected_paths=fx["protected"],
                run_dir=str(fx["run_dir"]),
                src_prefix=str(fx["shm"]),
                data_mount=str(fx["data"]),
                shm_mount=str(fx["shm"]),
                proc_root=str(fx["proc_dir"]),
                gpu_check_fn=lambda: {"ok": True, "gpu_count": 8, "gpus": [], "compute_apps": []},
            )
            self.assertEqual(rc2, 2)
            self.assertEqual(summary2["status"], "STOPPED_OPEN_PROCESSES")
            self.assertEqual(summary2["open_procs_count"], 1)

    def test_switch_end_to_end_cpu_smoke_idempotent_and_protected_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = self._build_stage1_completed_fixture(Path(td))
            idle_fn = lambda: {"ok": True, "gpu_count": 8, "gpus": [], "compute_apps": []}

            rc, summary = sm.run_switch(
                items=fx["items"],
                models_symlinks=fx["models_links"],
                cache_pairs=fx["cache_pairs"],
                data_offload_src=fx["data_offload_src"],
                data_offload_old=fx["data_offload_old"],
                protected_paths=fx["protected"],
                run_dir=str(fx["run_dir"]),
                src_prefix=str(fx["shm"]),
                data_mount=str(fx["data"]),
                shm_mount=str(fx["shm"]),
                proc_root=str(fx["proc_dir"]),
                gpu_check_fn=idle_fn,
            )
            self.assertEqual(rc, 0, summary)
            self.assertEqual(summary["status"], "STAGE2_SWITCH_AND_SMOKE_OK")
            self.assertEqual(summary["failures"], 0)
            self.assertEqual(summary["items_switched"], 2)
            self.assertEqual(summary["items_skipped"], 0)
            self.assertEqual(summary["models_links_updated"], 1)
            self.assertEqual(summary["cache_dirs_restored"], 2)
            self.assertEqual(summary["data_offload_status"], "RENAMED_TO_OLD")
            self.assertTrue(summary["protected_untouched_ok"])
            self.assertEqual(summary["smoke_weights_ok"], "1/1")
            self.assertEqual(summary["smoke_ckpts_ok"], "1/1")

            # Verify symlinks and .old_* preservation (NEVER deleted)
            for it in fx["items"]:
                self.assertTrue(os.path.islink(it.src))
                self.assertEqual(os.readlink(it.src), it.dst)
                old_p = Path(fx["shm"]) / f".old_{it.name}"
                self.assertTrue(old_p.is_dir() and not old_p.is_symlink())

            # Verify $BASE/models/ symlink repointed to /data/weights
            m_link, _, m_new = fx["models_links"][0]
            self.assertTrue(os.path.islink(m_link))
            self.assertEqual(os.readlink(m_link), m_new)

            # Verify cache paths are now real empty 0700 dirs and .old_data_offload preserved
            for orig_c, _ in fx["cache_pairs"]:
                self.assertTrue(os.path.isdir(orig_c) and not os.path.islink(orig_c))
                self.assertEqual(stat.S_IMODE(os.lstat(orig_c).st_mode), 0o700)
                self.assertEqual(os.listdir(orig_c), [])
            self.assertTrue(Path(fx["data_offload_old"]).is_dir())
            self.assertTrue((Path(fx["data_offload_old"]) / "cache" / "vllm" / "compiled.bin").is_file())
            self.assertFalse(Path(fx["data_offload_src"]).exists())

            # Verify protected t053_work and t036_a2_merged untouched
            self.assertTrue((Path(fx["shm"]) / "t053_work" / "cs_bsp_27b_sft_merged").is_file())
            self.assertFalse(os.path.islink(Path(fx["shm"]) / "t053_work"))
            self.assertTrue((Path(fx["shm"]) / "t036_a2_merged").is_dir())

            # Verify restore_shm_links.sh installed with mode 0700
            rpath = Path(summary["restore_script_installed"])
            self.assertTrue(rpath.is_file())
            self.assertEqual(stat.S_IMODE(os.lstat(rpath).st_mode), 0o700)

            # Idempotent rerun of switch -> skips cleanly, smoke still passes
            rc2, summary2 = sm.run_switch(
                items=fx["items"],
                models_symlinks=fx["models_links"],
                cache_pairs=fx["cache_pairs"],
                data_offload_src=fx["data_offload_src"],
                data_offload_old=fx["data_offload_old"],
                protected_paths=fx["protected"],
                run_dir=str(fx["run_dir"]),
                src_prefix=str(fx["shm"]),
                data_mount=str(fx["data"]),
                shm_mount=str(fx["shm"]),
                proc_root=str(fx["proc_dir"]),
                gpu_check_fn=idle_fn,
            )
            self.assertEqual(rc2, 0, summary2)
            self.assertEqual(summary2["items_switched"], 0)
            self.assertEqual(summary2["items_skipped"], 2)
            self.assertEqual(summary2["models_links_skipped"], 1)
            self.assertEqual(summary2["cache_dirs_skipped"], 2)
            self.assertEqual(summary2["data_offload_status"], "SKIPPED_ALREADY_OLD")
            self.assertEqual(summary2["smoke_weights_ok"], "1/1")
            self.assertEqual(summary2["smoke_ckpts_ok"], "1/1")

    def test_switch_refuses_real_dir_in_models_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = self._build_stage1_completed_fixture(Path(td))
            m_link = Path(fx["models_links"][0][0])
            os.unlink(str(m_link))
            m_link.mkdir()  # real dir, NOT a symlink -> must refuse
            rc, summary = sm.run_switch(
                items=fx["items"],
                models_symlinks=fx["models_links"],
                cache_pairs=fx["cache_pairs"],
                data_offload_src=fx["data_offload_src"],
                data_offload_old=fx["data_offload_old"],
                protected_paths=fx["protected"],
                run_dir=str(fx["run_dir"]),
                src_prefix=str(fx["shm"]),
                data_mount=str(fx["data"]),
                shm_mount=str(fx["shm"]),
                proc_root=str(fx["proc_dir"]),
                gpu_check_fn=lambda: {"ok": True, "gpu_count": 8, "gpus": [], "compute_apps": []},
            )
            self.assertEqual(rc, 2)
            self.assertEqual(summary["status"], "STOPPED_PRECHECK_MODELS_LINK")
            self.assertTrue(m_link.is_dir() and not m_link.is_symlink())
            self.assertFalse(os.path.islink(fx["items"][0].src))

    def test_safetensors_header_rejects_corrupt_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.safetensors"
            bad.write_bytes(struct.pack("<Q", 999999) + b"{}")
            ok, _, reason = sm._verify_safetensors_header(str(bad))
            self.assertFalse(ok)
            self.assertIn("SAFETENSORS_BAD_HEADER_LEN", reason)

    def test_restore_shm_links_script_synthetic_replay(self) -> None:
        restore_sh = SCRIPT_DIR / "restore_shm_links.sh"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shm = root / "post_reboot_shm"
            data_base = root / "data_base"
            for name, sub in (
                ("Qwen3.6-27B", "weights"),
                ("t026_archive", "shm_archive"),
                ("t035_ckpt", "shm_archive"),
                ("t036_a2_lora", "shm_archive"),
                ("t036_ra_lora", "shm_archive"),
                ("t052_work", "shm_archive"),
                ("Qwen4-35B-A3B", "weights"),
                ("Eduardo-27b-3bbf17e", "weights"),
                ("Meta-Llama-3.1-8B-Instruct", "weights"),
            ):
                (data_base / sub / name).mkdir(parents=True)

            env = dict(os.environ, T055_SHM_GROUP=str(shm), T055_DATA_BASE=str(data_base))
            # First run: creates all 9 symlinks
            p1 = subprocess.run(["bash", str(restore_sh)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(p1.returncode, 0, p1.stdout + p1.stderr)
            self.assertIn("status: RESTORE_LINKS_OK", p1.stdout)
            self.assertIn("created: 9", p1.stdout)
            self.assertEqual(os.readlink(shm / "Qwen3.6-27B"), str(data_base / "weights" / "Qwen3.6-27B"))

            # Second run: idempotent skip 9/9
            p2 = subprocess.run(["bash", str(restore_sh)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
            self.assertIn("created: 0", p2.stdout)
            self.assertIn("skipped: 9", p2.stdout)

            # Conflict test: replace one link with a real dir -> refuses to overwrite
            os.unlink(str(shm / "t052_work"))
            (shm / "t052_work").mkdir()
            p3 = subprocess.run(["bash", str(restore_sh)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(p3.returncode, 2)
            self.assertIn("status: RESTORE_LINKS_FAILED", p3.stdout)
            self.assertTrue((shm / "t052_work").is_dir() and not (shm / "t052_work").is_symlink())


class TestShmMigrateStage3Cleanup(unittest.TestCase):
    def _build_stage2_completed_fixture(self, root: Path):
        s2_helper = TestShmMigrateStage2Switch()
        fx = s2_helper._build_stage1_completed_fixture(root)
        rc2, sum2 = sm.run_switch(
            items=fx["items"],
            models_symlinks=fx["models_links"],
            cache_pairs=fx["cache_pairs"],
            data_offload_src=fx["data_offload_src"],
            data_offload_old=fx["data_offload_old"],
            protected_paths=fx["protected"],
            run_dir=str(fx["run_dir"]),
            src_prefix=str(fx["shm"]),
            data_mount=str(fx["data"]),
            shm_mount=str(fx["shm"]),
            proc_root=str(fx["proc_dir"]),
            gpu_check_fn=lambda: {"ok": True, "gpu_count": 8, "gpus": [], "compute_apps": []},
        )
        self.assertEqual(rc2, 0, sum2)
        fx["whitelist"] = (
            str(fx["shm"] / ".old_Qwen3.6-27B"),
            str(fx["shm"] / ".old_t026_archive"),
            fx["data_offload_old"],
        )
        return fx

    def test_cleanup_rejects_non_whitelisted_targets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = self._build_stage2_completed_fixture(Path(td))
            t053 = str(fx["shm"] / "t053_work")
            with self.assertRaises(ValueError):
                sm._safe_delete_tree_nofollow(
                    root_dir=t053,
                    expected_uid=os.getuid(),
                    allowed_prefix=str(fx["shm"]),
                    allowed_whitelist=fx["whitelist"],
                )
            rc, summary = sm.run_cleanup(
                items=fx["items"],
                cleanup_whitelist=fx["whitelist"],
                cache_pairs=fx["cache_pairs"],
                data_offload_old=fx["data_offload_old"],
                protected_paths=fx["protected"],
                run_dir=str(fx["run_dir"]),
                src_prefix=str(fx["shm"]),
                data_mount=str(fx["data"]),
                shm_mount=str(fx["shm"]),
                proc_root=str(fx["proc_dir"]),
                extra_targets=(t053,),
            )
            self.assertEqual(rc, 2)
            self.assertEqual(summary["status"], "STOPPED_NOT_IN_WHITELIST")
            for p in fx["whitelist"]:
                self.assertTrue(os.path.isdir(p))
            self.assertTrue((Path(t053) / "cs_bsp_27b_sft_merged").is_file())

    def test_cleanup_blocks_when_stage1_missing_or_symlink_wrong_or_open_proc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fx = self._build_stage2_completed_fixture(Path(td))

            # Case 1: missing stage1 summary -> zero deletion
            rc1, sum1 = sm.run_cleanup(
                items=fx["items"],
                cleanup_whitelist=fx["whitelist"],
                cache_pairs=fx["cache_pairs"],
                data_offload_old=fx["data_offload_old"],
                protected_paths=fx["protected"],
                run_dir=str(Path(td) / "empty_run"),
                src_prefix=str(fx["shm"]),
                data_mount=str(fx["data"]),
                shm_mount=str(fx["shm"]),
                proc_root=str(fx["proc_dir"]),
            )
            self.assertEqual(rc1, 2)
            self.assertEqual(sum1["status"], "STOPPED_STAGE1_NOT_VERIFIED")
            for p in fx["whitelist"]:
                self.assertTrue(os.path.isdir(p))

            # Case 2: open process holding .old_Qwen3.6-27B -> zero deletion
            fake_pid = fx["proc_dir"] / "777777"
            (fake_pid / "fd").mkdir(parents=True)
            os.symlink(
                str(Path(fx["shm"]) / ".old_Qwen3.6-27B" / "config.json"),
                str(fake_pid / "fd" / "5"),
            )
            rc2, sum2 = sm.run_cleanup(
                items=fx["items"],
                cleanup_whitelist=fx["whitelist"],
                cache_pairs=fx["cache_pairs"],
                data_offload_old=fx["data_offload_old"],
                protected_paths=fx["protected"],
                run_dir=str(fx["run_dir"]),
                src_prefix=str(fx["shm"]),
                data_mount=str(fx["data"]),
                shm_mount=str(fx["shm"]),
                proc_root=str(fx["proc_dir"]),
            )
            self.assertEqual(rc2, 2)
            self.assertEqual(sum2["status"], "STOPPED_OPEN_PROCESSES")
            self.assertEqual(sum2["open_procs_count"], 1)
            for p in fx["whitelist"]:
                self.assertTrue(os.path.isdir(p))
            os.unlink(str(fake_pid / "fd" / "5"))

            # Case 3: active symlink points to wrong target -> zero deletion
            wrong_dir = Path(td) / "wrong_target"
            wrong_dir.mkdir()
            os.unlink(fx["items"][0].src)
            os.symlink(str(wrong_dir), fx["items"][0].src)
            rc3, sum3 = sm.run_cleanup(
                items=fx["items"],
                cleanup_whitelist=fx["whitelist"],
                cache_pairs=fx["cache_pairs"],
                data_offload_old=fx["data_offload_old"],
                protected_paths=fx["protected"],
                run_dir=str(fx["run_dir"]),
                src_prefix=str(fx["shm"]),
                data_mount=str(fx["data"]),
                shm_mount=str(fx["shm"]),
                proc_root=str(fx["proc_dir"]),
            )
            self.assertEqual(rc3, 2)
            self.assertEqual(sum3["status"], "STOPPED_SYMLINK_MISMATCH")
            for p in fx["whitelist"]:
                self.assertTrue(os.path.isdir(p))

    def test_cleanup_never_follows_symlinks_protects_t053_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = self._build_stage2_completed_fixture(root)

            # Place an internal symlink inside .old_data_offload pointing to an outside secret dir
            outside = root / "outside_precious"
            outside.mkdir()
            (outside / "do_not_delete.txt").write_text("alive", encoding="utf-8")
            os.symlink(str(outside), str(Path(fx["data_offload_old"]) / "escape_link"))

            rc, summary = sm.run_cleanup(
                items=fx["items"],
                cleanup_whitelist=fx["whitelist"],
                cache_pairs=fx["cache_pairs"],
                data_offload_old=fx["data_offload_old"],
                protected_paths=fx["protected"],
                run_dir=str(fx["run_dir"]),
                src_prefix=str(fx["shm"]),
                data_mount=str(fx["data"]),
                shm_mount=str(fx["shm"]),
                proc_root=str(fx["proc_dir"]),
            )
            self.assertEqual(rc, 0, summary)
            self.assertEqual(summary["status"], "STAGE3_CLEANUP_OK")
            self.assertEqual(summary["failures"], 0)
            self.assertEqual(summary["targets_deleted"], 3)
            self.assertEqual(summary["symlinks_deleted"], 1)
            self.assertGreater(summary["bytes_freed"], 0)
            self.assertTrue(summary["protected_untouched_ok"])

            # All .old_* targets deleted
            for p in fx["whitelist"]:
                self.assertFalse(os.path.lexists(p))

            # Outside symlink target MUST be 100% untouched (never followed symlink!)
            self.assertTrue((outside / "do_not_delete.txt").is_file())
            self.assertEqual((outside / "do_not_delete.txt").read_text(encoding="utf-8"), "alive")

            # Active symlinks, /data copies, and protected t053_work MUST be intact
            for it in fx["items"]:
                self.assertTrue(os.path.islink(it.src))
                self.assertTrue(os.path.isdir(it.dst))
                self.assertEqual(os.path.realpath(it.src), os.path.realpath(it.dst))
            self.assertTrue((Path(fx["shm"]) / "t053_work" / "cs_bsp_27b_sft_merged").is_file())
            self.assertTrue((Path(fx["shm"]) / "t036_a2_merged").is_dir())

            # Idempotent rerun -> skips all 3 cleanly
            rc2, summary2 = sm.run_cleanup(
                items=fx["items"],
                cleanup_whitelist=fx["whitelist"],
                cache_pairs=fx["cache_pairs"],
                data_offload_old=fx["data_offload_old"],
                protected_paths=fx["protected"],
                run_dir=str(fx["run_dir"]),
                src_prefix=str(fx["shm"]),
                data_mount=str(fx["data"]),
                shm_mount=str(fx["shm"]),
                proc_root=str(fx["proc_dir"]),
            )
            self.assertEqual(rc2, 0, summary2)
            self.assertEqual(summary2["targets_deleted"], 0)
            self.assertEqual(summary2["targets_skipped_gone"], 3)


if __name__ == "__main__":
    unittest.main()
