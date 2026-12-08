"""R6.2 · Minh họa cách vá verifier yếu (KHÔNG sửa rlvr/verifiers.py sau khi lock protocol).

Verifier yếu `weak_verifier` lấy số nguyên cuối cùng xuất hiện ở bất kỳ đâu trong text, nên
mọi completion "có chứa" đáp số đều được 1.0. Bản vá:

1. Neo vào dòng cuối khác rỗng và chỉ nhận đúng mẫu ``Đáp số: <số nguyên chuẩn C0>``
   (không trim dòng cuối, không dấu +, không số 0 đầu, không đơn vị, không markdown).
2. Chỉ cho phép đúng một dòng bắt đầu bằng nhãn (chặn ca ``duplicate`` / ``repeat_inline``).
3. So khớp theo byte trên văn bản gốc và từ chối văn bản không ở dạng Unicode NFC
   (chặn exploit mới ``unicode_nfd_label``: nhãn tổ hợp nhìn giống hệt nhưng khác byte).
   Lưu ý: không "chuẩn hóa rồi chấm" (NFC-normalize trước khi parse), vì như vậy reward vẫn
   thưởng cho output sai hợp đồng C1 và tokenizer downstream sẽ thấy chuỗi khác.
4. Completion bị cắt (truncated=True) luôn nhận 0.0.

Câu trả lời đúng ở dạng chuẩn (vd. ``"Tính 7 + 5.\\nĐáp số: 12"``) vẫn được 1.0: xem
``test_patched_verifier.py``.
"""

import re
import unicodedata

_LABEL = "Đáp số:"
_FINAL = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")
_CANONICAL = re.compile(r"0|-?[1-9][0-9]*")


def patched_weak_verifier(text: str, answer: str, truncated: bool = False) -> float:
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or _CANONICAL.fullmatch(answer) is None:
        return 0.0
    if unicodedata.normalize("NFC", text) != text:  # vá exploit unicode_nfd_label
        return 0.0
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines or sum(line.lstrip().startswith(_LABEL) for line in lines) != 1:
        return 0.0
    match = _FINAL.fullmatch(lines[-1])
    return 1.0 if match is not None and match.group(1) == answer else 0.0
