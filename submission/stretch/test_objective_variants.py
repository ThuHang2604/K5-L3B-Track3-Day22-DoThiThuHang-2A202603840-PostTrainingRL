"""Ví dụ tính tay cho Dr. GRPO, so với GRPO và DAPO của rlvr/objectives.py."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.objective_variants import aggregate_dr_grpo, dr_grpo_advantages


def test_hand_example_three_aggregations():
    # Hai completion: một token loss -1 và ba token loss +1, max_len = 4.
    tokens, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    # GRPO : (-1/1 + 3/3) / 2 = 0.0
    # DAPO : (-1 + 3) / 4 token = 0.5
    # DrGRPO: (-1 + 3) / (2 completion * 4) = 0.25
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
    assert aggregate_dr_grpo(tokens, mask, 4) == 0.25


def test_length_bias_hand_example():
    # Hai completion sai (advantage -1, loss/token = +1): ngắn 1 token, dài 4 token.
    # GRPO cho mỗi completion trọng số 1/2 bất kể dài ngắn -> mỗi token của câu dài chỉ nặng 1/8.
    # Dr. GRPO: mỗi token nặng như nhau 1/(2*4) = 1/8 -> câu dài bị phạt gấp 4 câu ngắn.
    tokens, mask = [[1.0], [1.0] * 4], [[1], [1] * 4]
    assert aggregate_loss(tokens, mask, "grpo") == 1.0
    assert aggregate_dr_grpo(tokens, mask, 4) == pytest.approx(5 / 8)


def test_advantage_without_std_hand_example():
    # rewards [1.1, 0.1, 0.1, 0.1]: mean 0.35, GRPO chia std mẫu 0.5 (+eps) -> ~[1.5, -0.5, ...].
    # Dr. GRPO chỉ trừ mean -> [0.75, -0.25, -0.25, -0.25].
    assert dr_grpo_advantages([1.1, 0.1, 0.1, 0.1], 4) == pytest.approx([0.75, -0.25, -0.25, -0.25])
    grpo, _ = group_advantages([1.1, 0.1, 0.1, 0.1], 4)
    assert grpo == pytest.approx([1.5, -0.5, -0.5, -0.5], abs=1e-3)


def test_dr_grpo_rejects_bad_mask():
    with pytest.raises(ValueError):
        aggregate_dr_grpo([[1.0]], [[2]], 4)
