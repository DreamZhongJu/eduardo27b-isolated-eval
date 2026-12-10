"""Unit tests for T-053 Stage 3 wrapup backup & re-merge verifier (Inbox item 8B)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from training.cs_bsp_t053.stage3_wrapup_backup import (
    backup_adapter_with_sha256,
    compare_merged_shards_sha256,
    parse_sha256_manifest,
    persist_repro_metadata,
    sha256_file,
    verify_persistent_base_copy,
)


class WrapupBackupAndRemergeTests(unittest.TestCase):
    def test_persistent_base_requires_prefix_and_verifies_hashes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir = root / "data_fake" / "weights" / "Qwen3.6-27B"
            base_dir.mkdir(parents=True)
            (base_dir / "config.json").write_text('{"model_type":"qwen"}', encoding="utf-8")
            (base_dir / "model.safetensors").write_bytes(b"weights-bytes-v1")

            h_cfg = sha256_file(base_dir / "config.json")
            h_w = sha256_file(base_dir / "model.safetensors")
            manifest = root / "sha256_27B.txt"
            manifest.write_text(f"{h_cfg}  config.json\n{h_w}  model.safetensors\n", encoding="utf-8")
            self.assertEqual(parse_sha256_manifest(manifest)["config.json"], h_cfg)

            # Wrong prefix (simulates /dev/shm instead of /data) -> rejected
            bad_prefix = verify_persistent_base_copy(
                base_candidates=[base_dir],
                sha256_txt=manifest,
                require_prefix="/definitely_not_here/",
            )
            self.assertFalse(bad_prefix["ok"])
            self.assertEqual(bad_prefix["reason"], "PERSISTENT_BASE_NOT_FOUND_UNDER_DATA")

            # Matching prefix + hashes -> PASS
            ok = verify_persistent_base_copy(
                base_candidates=[base_dir],
                sha256_txt=manifest,
                require_prefix=str(root / "data_fake"),
            )
            self.assertTrue(ok["ok"], ok)
            self.assertEqual(ok["n_verified"], 2)

            # Tampered file -> FAIL
            (base_dir / "model.safetensors").write_bytes(b"corrupted")
            bad_hash = verify_persistent_base_copy(
                base_candidates=[base_dir],
                sha256_txt=manifest,
                require_prefix=str(root / "data_fake"),
            )
            self.assertFalse(bad_hash["ok"])
            self.assertEqual(len(bad_hash["issues"]), 1)

    def test_adapter_backup_and_repro_metadata_zero_text(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src_adapter"
            dst = root / "dst_backup"
            s2 = root / "stage2_sft"
            src.mkdir()
            (src / "adapter_config.json").write_text('{"r":64,"lora_alpha":128}', encoding="utf-8")
            (src / "adapter_model.safetensors").write_bytes(b"\x01\x02\x03" * 200)

            res = backup_adapter_with_sha256(src_adapter_dir=src, dst_backup_dir=dst)
            self.assertTrue(res["ok"])
            self.assertEqual(res["n_files"], 2)
            sums = parse_sha256_manifest(dst / "SHA256SUMS")
            self.assertEqual(len(sums), 2)
            self.assertEqual(sums["adapter_model.safetensors"], sha256_file(src / "adapter_model.safetensors"))

            # Repro metadata must NOT leak prompt_text or completion_text
            val_jsonl = root / "val_full.jsonl"
            val_jsonl.write_text(
                json.dumps(
                    {
                        "source_id": "prob_1",
                        "dialogue_idx": 0,
                        "turn_num": 1,
                        "n_prompt_tokens": 100,
                        "n_total_tokens": 250,
                        "tail_action": "moved",
                        "prompt_text": "SECRET_PROBLEM_TEXT",
                        "completion_text": "SECRET_TUTOR_TEXT",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            hist_json = s2 / "sft_train_history.json"
            s2.mkdir()
            hist_json.write_text(
                json.dumps({"config": {"lr": 2e-5}, "best_epoch": 3, "best_val_loss": 0.156, "val_loss_epoch0": 0.443}),
                encoding="utf-8",
            )
            meta = persist_repro_metadata(
                val_jsonl=val_jsonl, history_json=hist_json, adapter_backup_dir=dst, stage2_sft_dir=s2
            )
            self.assertEqual(meta["val_347_ids"]["n_examples"], 1)
            raw_ids = (s2 / "val_347_ids.json").read_text(encoding="utf-8")
            self.assertNotIn("SECRET_PROBLEM_TEXT", raw_ids)
            self.assertNotIn("SECRET_TUTOR_TEXT", raw_ids)
            self.assertTrue((s2 / "sft_train_config_snapshot.json").is_file())

    def test_compare_merged_shards_exact_and_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ex, re = root / "existing", root / "remerged"
            ex.mkdir(); re.mkdir()
            for d in (ex, re):
                (d / "model-00001-of-00002.safetensors").write_bytes(b"shard1-identical")
                (d / "model-00002-of-00002.safetensors").write_bytes(b"shard2-identical")
                (d / "config.json").write_text('{"a":1}', encoding="utf-8")

            ok = compare_merged_shards_sha256(existing_merged_dir=ex, remerged_dir=re)
            self.assertTrue(ok["all_shards_match"])
            self.assertEqual(ok["n_shards"], 2)
            self.assertEqual(ok["mismatched_shards"], [])

            # 1-byte difference in shard 2 -> FAIL
            (re / "model-00002-of-00002.safetensors").write_bytes(b"shard2-identicaL")
            bad = compare_merged_shards_sha256(existing_merged_dir=ex, remerged_dir=re)
            self.assertFalse(bad["all_shards_match"])
            self.assertEqual(bad["mismatched_shards"], ["model-00002-of-00002.safetensors"])


if __name__ == "__main__":
    unittest.main()
