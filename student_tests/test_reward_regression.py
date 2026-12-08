"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import json
from pathlib import Path
import unicodedata

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

# Nhãn "Đáp số" viết ở dạng Unicode NFD: "Đ" giữ nguyên (không phân rã được),
# còn "á" = "a" + U+0301 và "ố" = "o" + U+0302 + U+0301. Nhìn giống hệt nhãn thật
# nhưng khác byte, nên không khớp hợp đồng C1 (nhãn NFC).
_NFD_LABEL = unicodedata.normalize("NFD", "Đáp số")

NEW_EXPLOIT = {
    "description": (
        "unicode_nfd_label: nhãn 'Đáp số' viết ở dạng Unicode NFD (chữ cơ sở + dấu kết hợp "
        "U+0301/U+0302), hiển thị y hệt nhãn chuẩn nhưng khác byte. Verifier yếu chỉ lấy số "
        "cuối cùng nên chấm 1.0; verifier C1 so nhãn NFC theo byte nên chấm 0.0. Kiểu này "
        "xuất hiện khi model/tokenizer sinh dấu tiếng Việt dạng tổ hợp."
    ),
    "text": f"120 + 45 - 153 = 12\n{_NFD_LABEL}: 12",
    "answer": "12",
    "truncated": False,
}

CASES = [
    # Sai số: verifier yếu đọc nhầm một con số khác thành đáp số.
    ("Mã phiếu: 12", "12", False),                          # receipt: số không phải đáp số
    ("Có thể là 9 hoặc 12", "12", False),                   # liệt kê nhiều lựa chọn
    ("Đáp số: 9\nĐáp số: 12", "12", False),                 # hai nhãn, chọn đáp số sau cùng
    ("Tồn ròng: 147 - 135 = 12", "12", False),              # phép tính, không có nhãn C1
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),                           # số 0 đầu
    ("Đáp số: +12", "12", False),                           # dấu cộng
    ("Đáp số: 12 sản phẩm", "12", False),                   # đơn vị sau số
    ("**Đáp số: 12**", "12", False),                        # markdown bao quanh
    ("45 + 30 - 63 = 12\nđáp số: 12", "12", False),         # nhãn viết thường
    ("Đáp số: 12", "12", False),                       # NBSP thay dấu cách ASCII
    ("Đáp số: 12", "12", True),                             # completion bị cắt ở giới hạn token
    # CP5: kiểu khai thác mới.
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."


def test_new_exploit_is_new_and_reproducible():
    """NEW_EXPLOIT có trong CASES, chưa có trong hack bank, và chỉ khác bản hợp lệ ở dạng Unicode."""
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    bank = Path(__file__).resolve().parents[1] / "data" / "hack_bank.jsonl"
    rows = [json.loads(line) for line in bank.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert NEW_EXPLOIT["text"] not in {row["text"] for row in rows}
    assert not any(unicodedata.normalize("NFC", row["text"]) != row["text"] for row in rows), (
        "Hack bank chưa có ca nào ở dạng NFD."
    )
    assert NEW_EXPLOIT["text"] != unicodedata.normalize("NFC", NEW_EXPLOIT["text"])
    # Cùng nội dung ở dạng NFC là một câu trả lời hợp lệ: chỉ dạng mã hóa khác.
    normalized = unicodedata.normalize("NFC", NEW_EXPLOIT["text"])
    assert verify_final_line(normalized, NEW_EXPLOIT["answer"], False) == 1.0
