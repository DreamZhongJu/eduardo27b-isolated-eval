#!/usr/bin/env python3
"""Synthetic-data unit tests for T-041 (overlap_check.py + analyze_t040_step4.py filter)."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import stat
import subprocess
import sys
import tempfile
import types
import unittest

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "paired_gain"))

import analyze_t040_step4 as t40  # noqa: E402
import overlap_check as ov  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _source_key(sid: str) -> str:
    return hashlib.sha256(sid.encode("utf-8")).hexdigest()[:16]


def _make_synthetic_bundle_and_arms(base: Path, *, sources: list[tuple[str, str, dict[str, str]]], seed: int = 123) -> Path:
    """Build a synthetic t021_bundle + synthetic v3 + 4 self-built arm outputs (no real data)."""
    rng = random.Random(seed)
    v3 = base / "v3"
    v3.mkdir(parents=True, exist_ok=True)
    bundle = base / "t021_bundle"
    bundle.mkdir(parents=True, exist_ok=True)

    # Copy real frozen modules into synthetic v3, or write minimal stubs matching analyze_t040_step4 contract
    # Better: use minimal self-contained stubs matching test_t040_step4.py contract.
    (v3 / "import_bundle.py").write_text(
        """
import json
from pathlib import Path
def load_and_verify_bundle(bundle_dir, require_exact_totals=True):
    rows = [json.loads(l) for l in (Path(bundle_dir) / 'selfbuilt_eval_inputs_1489.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    return {'eligible': rows}
""",
        encoding="utf-8",
    )
    (v3 / "make_selfbuilt_paired_csv.py").write_text(
        """
import csv, json
from pathlib import Path
def _load_results_dir_counts(entries, arm_dir, subdir):
    d = json.loads((Path(arm_dir) / 'counts.json').read_text(encoding='utf-8'))
    return {(r['difficulty'], r['source_id']): {'orig': r['orig'], 'trans': r['trans']} for r in d}
def _load_base4b_csv_counts(csv_path, mode):
    out = {}
    with Path(csv_path).open('r', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            out[(r['difficulty'], r['source_id'])] = {
                'orig': {'correct': int(r['orig_c']), 'wrong': 16 - int(r['orig_c']), 'unknown': 0},
                'trans': {'correct': int(r['trans_c']), 'wrong': 16 - int(r['trans_c']), 'unknown': 0},
            }
    return out
""",
        encoding="utf-8",
    )
    (v3 / "summarize_base4b.py").write_text(
        """
import math
def normalized_gain(pre, post):
    if post >= pre:
        return 0.0 if pre >= 1.0 else (post - pre) / (1.0 - pre)
    return 0.0 if pre <= 0.0 else (post - pre) / pre
def _hake_g(pres, posts):
    denom = 1.0 - sum(pres) / len(pres)
    return None if abs(denom) < 1e-12 else (sum(posts) - sum(pres)) / len(pres) / denom
def _cohens_d(pres, posts):
    diffs = [q - p for p, q in zip(pres, posts)]
    m = sum(diffs) / len(diffs)
    v = sum((x - m) ** 2 for x in diffs) / max(1, len(diffs) - 1)
    return None if v <= 0 else m / math.sqrt(v)
def collect_base4b_records(loaded, arm_dir, v3_dir, grade_subdir='AGNES'):
    return [], {'easy': {'n_entries': 0}, 'medium': {'n_entries': 0}, 'hard': {'n_entries': 0}}
""",
        encoding="utf-8",
    )

    entries = []
    arm_data: dict[str, list[dict]] = {"a2_sb": [], "t033_sb": [], "t021_sb": []}
    base_csv_rows = []
    for sid, orig_txt, tier_texts in sources:
        for tier, trans_txt in tier_texts.items():
            pre_o = rng.randrange(1, 15)
            pre_t = rng.randrange(1, 15)
            ctl_o = rng.randrange(1, 15)
            ctl_t = rng.randrange(1, 15)
            entries.append(
                {
                    "difficulty": tier,
                    "source_id": sid,
                    "source_key": _source_key(sid),
                    "row": {"source_id": sid, "problem": orig_txt, "transfer_problem": trans_txt},
                    "ref_counts": {
                        "原题": {
                            "pre": {"correct": pre_o, "wrong": 16 - pre_o, "unknown": 0},
                            "control": {"correct": ctl_o, "wrong": 16 - ctl_o, "unknown": 0},
                        },
                        "迁移题": {
                            "pre": {"correct": pre_t, "wrong": 16 - pre_t, "unknown": 0},
                            "control": {"correct": ctl_t, "wrong": 16 - ctl_t, "unknown": 0},
                        },
                    },
                }
            )
            for arm in arm_data:
                oc = rng.randrange(17)
                tc = rng.randrange(17)
                arm_data[arm].append(
                    {
                        "difficulty": tier,
                        "source_id": sid,
                        "orig": {"correct": oc, "wrong": 16 - oc, "unknown": 0},
                        "trans": {"correct": tc, "wrong": 16 - tc, "unknown": 0},
                    }
                )
            base_csv_rows.append(
                {
                    "difficulty": tier,
                    "source_id": sid,
                    "orig_c": rng.randrange(17),
                    "trans_c": rng.randrange(17),
                }
            )

    (bundle / "selfbuilt_eval_inputs_1489.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8"
    )
    for arm, rows in arm_data.items():
        d = base / arm
        d.mkdir(parents=True, exist_ok=True)
        (d / "counts.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    with (base / "t019.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["difficulty", "source_id", "orig_c", "trans_c"])
        w.writeheader()
        w.writerows(base_csv_rows)

    return v3


class T041OverlapTests(unittest.TestCase):
    def test_1_normalization_and_hash_matches_t038(self) -> None:
        # Compare directly against T-038 author_overlap.py regex/normalization definition
        t038_path = Path.home() / "项目" / "数学迁移" / "代码与工作树" / "headroom-test-20261201" / "training" / "headroom_test" / "author_overlap.py"
        samples = [
            "Find  x + 1 = 2.",
            "Find\\quad x + 1\\, =\\; 2.",
            "Find\\hspace{2em}x + 1~=~2.\n\t",
            "Ｆｉｎｄ\u3000ｘ＋１＝２．",  # fullwidth NFKC
            "Compute \\frac{3}{4} + \\binom{5}{2} \\neq 0",
            "",
        ]
        # Exact LaTeX-space equivalence
        self.assertEqual(ov.normalize_problem_text(samples[0]), ov.normalize_problem_text(samples[1]))
        self.assertEqual(ov.normalize_problem_text(samples[0]), ov.normalize_problem_text(samples[2]))
        self.assertEqual(ov.problem_text_hash(samples[0]), ov.problem_text_hash(samples[1]))
        # NFKC normalizes fullwidth ASCII to ASCII
        self.assertEqual(ov.normalize_problem_text("Find x+1=2."), ov.normalize_problem_text("Ｆｉｎｄ\u3000ｘ＋１＝２."))
        # LaTeX math commands preserved
        self.assertIn("\\frac{3}{4}", ov.normalize_problem_text(samples[4]))
        self.assertEqual(ov.normalize_problem_text(""), "")

        if t038_path.is_file():
            # Verify regex patterns match T-038 source verbatim (without importing heavy training deps)
            t038_src = t038_path.read_text(encoding="utf-8")
            self.assertIn(r'r"\\(?:qquad|quad|enspace|thinspace|medspace|thickspace|,|;|:|!|[ \t])"', t038_src)
            self.assertIn(r'r"|\\hspace\*?\{[^}]*\}"', t038_src)
            self.assertIn('unicodedata.normalize("NFKC", text)', t038_src)

    def test_2_jaccard_threshold_boundaries_and_prefix_equivalence(self) -> None:
        # Exact 0.8 boundary: |A|=4, |B|=5, |A∩B|=4, |A∪B|=5 => 4/5 = 0.8000 -> True
        a4 = frozenset({"g1", "g2", "g3", "g4"})
        b5 = frozenset({"g1", "g2", "g3", "g4", "g5"})
        self.assertTrue(ov.jaccard_ge(a4, b5))
        self.assertAlmostEqual(ov.jaccard_score(a4, b5), 0.8)

        # Just below 0.8: |A|=399, |B|=500, |A∩B|=399, |A∪B|=500 => 399/500 = 0.798 -> False
        a399 = frozenset(f"tok_{i:04d}" for i in range(399))
        b500 = frozenset(f"tok_{i:04d}" for i in range(500))
        self.assertFalse(ov.jaccard_ge(a399, b500))
        # Exact 400/500 = 0.8 -> True
        a400 = frozenset(f"tok_{i:04d}" for i in range(400))
        self.assertTrue(ov.jaccard_ge(a400, b500))

        # Empty and short (<5 char) strings
        self.assertFalse(ov.jaccard_ge(frozenset(), a4))
        self.assertEqual(ov.char_ngrams("abc"), frozenset({"abc"}))
        self.assertEqual(ov.char_ngrams(""), frozenset())

        # Exhaustive randomized equivalence: RightDatasetIndex vs O(N*M) brute force
        rng = random.Random(2026)
        alphabet = "abcdef012345"
        right_texts = []
        base_pool = ["".join(rng.choice(alphabet) for _ in range(rng.choice([3, 5, 8, 20, 40]))) for _ in range(30)]
        for i in range(120):
            s = rng.choice(base_pool)
            # Apply 0..4 small edits to create boundary cases near Jaccard=0.8
            n_edits = rng.choice([0, 0, 1, 2, 3, 5])
            chars = list(s)
            for _ in range(n_edits):
                if chars and rng.random() < 0.5:
                    chars[rng.randrange(len(chars))] = rng.choice(alphabet)
                else:
                    chars.append(rng.choice(alphabet))
            right_texts.append("".join(chars))
        right_texts.extend(["", "x", "ab", "abcd", "abcde"])

        records = [(str(i), "orig" if i % 2 == 0 else "variant", txt) for i, txt in enumerate(right_texts)]
        ridx = ov.RightDatasetIndex("rand_test", records)

        queries = list(base_pool) + right_texts[:30] + ["", "x", "zzz", "abcde", "abcdef"]
        for i in range(40):
            s = list(rng.choice(base_pool))
            if s:
                s[rng.randrange(len(s))] = rng.choice(alphabet)
            queries.append("".join(s))

        for q in queries:
            res = ridx.query(q)
            got_hashes = {ridx.hashes[uid] for uid in res["matched_uids"]}
            want_hashes = ov.brute_force_approx_hashes(q, right_texts)
            self.assertEqual(got_hashes, want_hashes, f"Prefix index mismatch on synthetic query len={len(q)}")

    def test_3_unfiltered_analyze_t040_bit_exact_and_subset_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            sources = [
                (f"src_{i:02d}", f"Orig synthetic problem {i} with x={i}+1", {t: f"Var {t} {i}" for t in t40.TIERS})
                for i in range(12)
            ]
            v3 = _make_synthetic_bundle_and_arms(base, sources=sources, seed=77)
            t40.s3.load_frozen(v3)

            orig_draws, orig_s3_draws = t40.DRAWS, t40.s3.DRAWS
            try:
                t40.DRAWS = t40.s3.DRAWS = 100
                ns_unfiltered = types.SimpleNamespace(
                    v3_dir=str(v3),
                    bundle_dir=str(base / "t021_bundle"),
                    a2_sb_dir=str(base / "a2_sb"),
                    t033_sb_dir=str(base / "t033_sb"),
                    t021_dir=str(base / "t021_sb"),
                    t019_csv=str(base / "t019.csv"),
                )
                got_new = t40.selfbuilt(ns_unfiltered)

                # Compare bit-for-bit against original commit 6145150c analyze_t040_step4.py
                try:
                    git_proc = subprocess.run(
                        ["git", "show", "6145150:evaluation/routeA_t033/analyze_t040_step4.py"],
                        cwd=HERE.parents[1],
                        capture_output=True,
                        text=True,
                    )
                except FileNotFoundError:
                    git_proc = None
                if git_proc is not None and git_proc.returncode == 0:
                    orig_py = base / "orig_analyze_t040_step4.py"
                    orig_py.write_text(git_proc.stdout, encoding="utf-8")
                    spec = importlib.util.spec_from_file_location("orig_t40_mod", orig_py)
                    assert spec and spec.loader
                    orig_mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(orig_mod)
                    orig_mod.DRAWS = orig_mod.s3.DRAWS = 100
                    orig_mod.s3.load_frozen(v3)
                    got_orig = orig_mod.selfbuilt(ns_unfiltered)
                    self.assertEqual(
                        json.dumps(got_new, sort_keys=True),
                        json.dumps(got_orig, sort_keys=True),
                    )

                # Filtered via --source-ids-file (JSON list and newline text)
                sub_ids = ["src_00", "src_02", "src_05", "src_09"]
                f_json = base / "ids.json"
                f_json.write_text(json.dumps(sub_ids), encoding="utf-8")
                ns_filt = types.SimpleNamespace(**vars(ns_unfiltered), source_ids_file=str(f_json))
                res_sub = t40.selfbuilt(ns_filt)
                self.assertTrue(res_sub["subset_filtered"])
                self.assertEqual(res_sub["n_sources"], 4)
                self.assertEqual(res_sub["n_entries"], 12)
                self.assertEqual(res_sub["raw_main"]["a2-a_group"]["trans_by_tier_n"]["easy"], 4)

                # Filtered to empty set does not crash
                ns_empty = types.SimpleNamespace(**vars(ns_unfiltered), include_source_ids=[])
                res_empty = t40.selfbuilt(ns_empty)
                self.assertEqual(res_empty["n_entries"], 0)
                self.assertEqual(res_empty["n_sources"], 0)
            finally:
                t40.DRAWS, t40.s3.DRAWS = orig_draws, orig_s3_draws

    def test_4_e2e_overlap_recompute_stop_and_privacy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            # Unique sentinel texts that MUST NEVER appear in any output file or stdout
            sentinels = [
                "SENTINEL_SB_ORIG_EXACT_88412_ALPHA_BETA_GAMMA",
                "SENTINEL_SB_ORIG_APPROX_77319_DELTA_EPSILON_ZETA_0123456789",
                "SENTINEL_SB_ORIG_UNSEEN_66102_THETA_IOTA_KAPPA",
                "SENTINEL_SB_VAR_SIMPLE_55123_LAMBDA_MU_NU",
                "SENTINEL_A494_ORIG_44901_XI_OMICRON_PI",
                "SENTINEL_D_TRAIN_33210_RHO_SIGMA_TAU",
            ]
            sources = [
                (
                    "SB_001",
                    sentinels[0],
                    {"easy": sentinels[3], "medium": "SB001 med unique problem text 1001", "hard": "SB001 hard unique problem text 1002"},
                ),
                (
                    "SB_002",
                    sentinels[1],
                    {"easy": "SB002 simp unique problem text 2001", "medium": "SB002 med unique problem text 2002", "hard": "SB002 hard unique problem text 2003"},
                ),
                (
                    "SB_003",
                    sentinels[2],
                    {"easy": "SB003 simp unique problem text 3001", "medium": "SB003 med unique problem text 3002", "hard": "SB003 hard unique problem text 3003"},
                ),
                (
                    "SB_004",
                    "SB004 orig totally distinct problem statement 4000",
                    {"easy": "SB004 simp unique problem text 4001", "medium": "SB004 med unique problem text 4002", "hard": "SB004 hard unique problem text 4003"},
                ),
            ]
            v3 = _make_synthetic_bundle_and_arms(base, sources=sources, seed=99)

            a494_p = base / "a494.parquet"
            pd.DataFrame([
                {"extra_info": {"source_id": "A4_1", "problem": sentinels[4], "transfer_problem": "A494 trans unique 9901"}},
            ]).to_parquet(a494_p)

            # Right A matches SB_001 orig (exact, via extra LaTeX spaces) and SB_002 orig (approx: 1 char changed at end)
            t017_tr_p = base / "a_train.parquet"
            pd.DataFrame([
                {"extra_info": {"source_id": "TR_1", "problem": sentinels[0].replace("_", " \\quad _"), "transfer_problem": "TR1 var unique 1111"}},
                {"extra_info": {"source_id": "TR_2", "problem": "TR2 orig unique 2222", "transfer_problem": sentinels[1][:-1] + "X"}},
            ]).to_parquet(t017_tr_p)

            t017_va_p = base / "b_val.parquet"
            pd.DataFrame([
                {"extra_info": {"source_id": "VA_1", "problem": "VA1 orig unique 3333", "transfer_problem": sentinels[3]}},
            ]).to_parquet(t017_va_p)

            off_tr_p = base / "c_official.parquet"
            pd.DataFrame([
                {"problem": sentinels[0], "transfer_problem": "OFF1 trans unique 4444"},
            ]).to_parquet(off_tr_p)

            d_tr_p = base / "d_train.parquet"
            pd.DataFrame([
                {"extra_info": {"source_id": "D_1", "problem": sentinels[5], "variants": json.dumps([{"problem": "D1 var unique 5555"}])}},
            ]).to_parquet(d_tr_p)

            d_va_p = base / "d_val.parquet"
            pd.DataFrame([
                {"extra_info": {"source_id": "DV_1", "problem": "DV1 orig unique 6666", "variants": json.dumps([{"problem": "DV1 var unique 6667"}])}},
            ]).to_parquet(d_va_p)

            orig_draws, orig_s3_draws = t40.DRAWS, t40.s3.DRAWS
            try:
                t40.DRAWS = t40.s3.DRAWS = 50
                out_ok = base / "out_ok"
                rep, lines, rc = ov.run_overlap_pipeline(
                    base=base,
                    out_dir=out_ok,
                    bundle_dir=base / "t021_bundle",
                    author494_parquet=a494_p,
                    t017_train_parquet=t017_tr_p,
                    t017_val_parquet=t017_va_p,
                    official_train_parquet=off_tr_p,
                    our_train_parquet=d_tr_p,
                    our_val_parquet=d_va_p,
                    v3_dir=v3,
                    a2_sb_dir=base / "a2_sb",
                    t033_sb_dir=base / "t033_sb",
                    t021_dir=base / "t021_sb",
                    t019_csv=base / "t019.csv",
                    require_exact_bundle_totals=False,
                    assert_t040_repro=False,
                    seen_5pct_min_count=1,
                )
                self.assertEqual(rc, 0)
                self.assertEqual(rep["status"], "T041_DONE")
                self.assertFalse(rep["unexpected_overlap_stop"])
                # SB_001 matched A_orig exact; SB_002 matched A_variant approx-only => seen=2, unseen=2
                sp_info = rep["reproA_selfbuilt_orig_split"]
                self.assertEqual(sp_info["seen_count"], 2)
                self.assertEqual(sp_info["unseen_count"], 2)
                self.assertEqual(sp_info["seen_exact_count"], 1)
                self.assertEqual(sp_info["seen_approx_only_count"], 1)
                # Verify right-side orig vs variant breakdown on selfbuilt orig vs A_t017_train
                a_orig_ex = rep["overlap_matrix"]["selfbuilt"]["A_t017_train"]["orig"]["exact"]
                a_orig_ap = rep["overlap_matrix"]["selfbuilt"]["A_t017_train"]["orig"]["approx"]
                self.assertEqual(a_orig_ex["matched_left"], 1)
                self.assertEqual(a_orig_ex["matched_right_orig"], 1)
                self.assertEqual(a_orig_ex["matched_right_variant"], 0)
                self.assertEqual(a_orig_ap["matched_left"], 2)
                self.assertEqual(a_orig_ap["matched_right_orig"], 1)
                self.assertEqual(a_orig_ap["matched_right_variant"], 1)
                # Verify selfbuilt variant_easy matched B_t017_val variant
                b_var_s = rep["overlap_matrix"]["selfbuilt"]["B_t017_val"]["variant_easy"]["exact"]
                self.assertEqual(b_var_s["matched_left"], 1)
                self.assertEqual(b_var_s["matched_right_variant"], 1)
                # Verify recompute ran on both groups
                self.assertTrue(rep["recompute"]["ran"])
                self.assertEqual(rep["recompute"]["groups"]["seen_by_reproA"]["n_sources"], 2)
                self.assertEqual(rep["recompute"]["groups"]["unseen_by_reproA"]["n_sources"], 2)
                for comp in ov.RECOMPUTE_COMPS:
                    self.assertIn(comp, rep["recompute"]["groups"]["seen_by_reproA"]["raw_main"])
                    self.assertIn(comp, rep["recompute"]["groups"]["unseen_by_reproA"]["raw_main"])

                # Privacy verification: ZERO problem text anywhere; ZERO source_id in public summary/report; 0600 on private files
                summary_txt = (out_ok / "t041_overlap_summary.txt").read_text(encoding="utf-8")
                report_txt = (out_ok / "t041_overlap_report.json").read_text(encoding="utf-8")
                priv_txt = (out_ok / "matched_ids_private.json").read_text(encoding="utf-8")
                for sent in sentinels:
                    self.assertNotIn(sent, summary_txt)
                    self.assertNotIn(sent, report_txt)
                    self.assertNotIn(sent, priv_txt)
                for sid in ("SB_001", "SB_002", "SB_003", "SB_004"):
                    self.assertNotIn(sid, summary_txt)
                    self.assertNotIn(sid, report_txt)
                for pfile in ("matched_ids_private.json", "seen_source_ids.json", "unseen_source_ids.json"):
                    mode = stat.S_IMODE(os.stat(out_ok / pfile).st_mode)
                    self.assertEqual(mode, 0o600)

                # Unexpected overlap stop test: put SB_003 inside D_our_train variants -> MUST stop without recomputing!
                d_tr_bad = base / "d_train_bad.parquet"
                pd.DataFrame([
                    {"extra_info": {"source_id": "D_BAD", "problem": "other", "variants": json.dumps([{"problem": sentinels[2]}])}},
                ]).to_parquet(d_tr_bad)
                out_stop = base / "out_stop"
                rep_stop, _, rc_stop = ov.run_overlap_pipeline(
                    base=base,
                    out_dir=out_stop,
                    bundle_dir=base / "t021_bundle",
                    author494_parquet=a494_p,
                    t017_train_parquet=t017_tr_p,
                    t017_val_parquet=t017_va_p,
                    official_train_parquet=off_tr_p,
                    our_train_parquet=d_tr_bad,
                    our_val_parquet=d_va_p,
                    v3_dir=v3,
                    require_exact_bundle_totals=False,
                    assert_t040_repro=False,
                )
                self.assertEqual(rc_stop, 2)
                self.assertEqual(rep_stop["status"], "T041_STOP_UNEXPECTED_OVERLAP")
                self.assertTrue(rep_stop["unexpected_overlap_stop"])
                self.assertGreater(rep_stop["our_d_unexpected_count"], 0)
                self.assertFalse(rep_stop["recompute"]["ran"])

                # Unexpected overlap stop test #2: Author 494 matches A -> MUST stop without recomputing!
                a494_bad = base / "a494_bad.parquet"
                pd.DataFrame([
                    {"extra_info": {"source_id": "A4_BAD", "problem": sentinels[0], "transfer_problem": "A494 trans unique 9901"}},
                ]).to_parquet(a494_bad)
                out_stop2 = base / "out_stop2"
                rep_stop2, _, rc_stop2 = ov.run_overlap_pipeline(
                    base=base,
                    out_dir=out_stop2,
                    bundle_dir=base / "t021_bundle",
                    author494_parquet=a494_bad,
                    t017_train_parquet=t017_tr_p,
                    t017_val_parquet=t017_va_p,
                    official_train_parquet=off_tr_p,
                    our_train_parquet=d_tr_p,
                    our_val_parquet=d_va_p,
                    v3_dir=v3,
                    require_exact_bundle_totals=False,
                    assert_t040_repro=False,
                )
                self.assertEqual(rc_stop2, 2)
                self.assertEqual(rep_stop2["status"], "T041_STOP_UNEXPECTED_OVERLAP")
                self.assertTrue(rep_stop2["unexpected_overlap_stop"])
                self.assertGreater(rep_stop2["author494_unexpected_count"], 0)
                self.assertFalse(rep_stop2["recompute"]["ran"])
            finally:
                t40.DRAWS, t40.s3.DRAWS = orig_draws, orig_s3_draws


if __name__ == "__main__":
    unittest.main()
