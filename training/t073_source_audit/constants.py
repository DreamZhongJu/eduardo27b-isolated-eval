"""Frozen constants for T-073 Stage 0."""
from __future__ import annotations

from fractions import Fraction

SPEC_VERSION = "t073-stage0-v1"
RUBRIC_VERSION = "t073-rubric-v1"
PROMPT_VERSION = "t073-blind-prompt-v1"
LABEL_SCHEMA_VERSION = "t073-label-schema-v1"
STATS_VERSION = "t073-stats-v1"

DEFAULT_INPUT_PATH = (
    "/data/users/zhujie/bzhang/a_group_pro5000/"
    "runs/t061_graph_rl_v1/stage3_dev500_k4/conversations_stage3.jsonl"
)
EXPECTED_INPUT_SHA256 = (
    "d780472bb60f792eed038012f87c47dd855fe6500beb4e2d2ac7945cf3a24d05"
)
DEFAULT_OUTPUT_DIR = (
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/t073_source_audit_v1"
)

ARMS = ("S0", "B40", "G40")
EVAL_ARMS = ("B40", "G40")
DIALOGUE_INDICES = (0, 1, 2, 3)

EXPECTED_ROWS = 6000
EXPECTED_TOPICS = 500
EXPECTED_U_TOPICS = 216
EXPECTED_F_TOPICS = 284
PICK_PER_STRATUM = 32
SEGMENTS_PER_TOPIC = 8
TOTAL_SEGMENTS = 512

EXPECTED_GATE_COUNTS = {
    "B40": {
        "both_pass": 1298,
        "teach_only": 627,
        "leak_only": 56,
        "both_rej": 19,
    },
    "G40": {
        "both_pass": 1140,
        "teach_only": 440,
        "leak_only": 347,
        "both_rej": 73,
    },
}

SAMPLING_PREFIX = "T073-v1|20261217|"
STRATUM_WEIGHTS = {
    "U": Fraction(EXPECTED_U_TOPICS, EXPECTED_TOPICS),
    "F": Fraction(EXPECTED_F_TOPICS, EXPECTED_TOPICS),
}

BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 42

STUDENT_OPENING_PREFIX = "This is the problem I am trying to understand: "
END_OF_CONVERSATION = "<end_of_conversation>"

VALID_LABELS = ("A", "B", "C", "D", "N", "X")
DECOMP_GROUPS = ("A", "B", "C+D", "N", "X")
