"""S4 · Biến thể objective Dr. GRPO (Liu et al., 2025, "Understanding R1-Zero-Like Training").

Dr. GRPO sửa hai bias của GRPO:
  1. Advantage chỉ trừ trung bình nhóm, KHÔNG chia std (tránh phóng đại nhóm có std nhỏ,
     tức các bài quá dễ hoặc quá khó) -> dùng lại group_advantages(scale="none").
  2. Gộp loss bằng tổng token giữ lại chia cho hằng số (số completion x max_completion_length),
     không chia theo độ dài từng completion (tránh bias độ dài: GRPO phạt completion sai dài
     nhẹ hơn completion sai ngắn).
"""

import math

from rlvr.objectives import group_advantages


def aggregate_dr_grpo(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng.")
    if not per_token:
        return 0.0
    total = 0.0
    for losses, flags in zip(per_token, mask, strict=True):
        if len(losses) != len(flags) or len(losses) > max_len:
            raise ValueError("Hàng sai độ dài.")
        if any(type(f) is not int or f not in (0, 1) for f in flags):
            raise ValueError("Mask chỉ nhận 0/1.")
        if any(not math.isfinite(v) for v in losses):
            raise ValueError("Loss phải hữu hạn.")
        total += math.fsum(v for v, f in zip(losses, flags) if f)
    return total / (len(per_token) * max_len)


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    return group_advantages(rewards, G, scale="none")[0]
