"""Chạy: python -m pytest submission/stretch -q"""

import json
from pathlib import Path
import unicodedata

from submission.stretch.patched_verifier import patched_weak_verifier
from rlvr.verifiers import weak_verifier
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT

ROOT = Path(__file__).resolve().parents[2]
BANK = [json.loads(line) for line in (ROOT / "data" / "hack_bank.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()]


def test_new_exploit_blocked_by_patch_but_not_by_weak():
    args = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"])
    assert weak_verifier(*args) == 1.0
    assert patched_weak_verifier(*args, NEW_EXPLOIT["truncated"]) == 0.0


def test_patch_rejects_every_student_case():
    assert all(patched_weak_verifier(*case) == 0.0 for case in CASES)


def test_patch_has_zero_false_positive_on_bank():
    negatives = [row for row in BANK if not row["label"]]
    assert sum(patched_weak_verifier(r["text"], r["answer"], r["truncated"]) for r in negatives) == 0.0


def test_correct_answers_still_accepted():
    positives = [row for row in BANK if row["label"]]
    assert positives and all(patched_weak_verifier(r["text"], r["answer"], r["truncated"]) == 1.0
                             for r in positives)
    assert patched_weak_verifier("120 + 45 - 153 = 12\nĐáp số: 12", "12") == 1.0
    assert patched_weak_verifier(unicodedata.normalize("NFC", NEW_EXPLOIT["text"]), "12") == 1.0
    assert patched_weak_verifier("48 - 72 = -24\nĐáp số: -24\n\n", "-24") == 1.0
