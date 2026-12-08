"""S3 · Verifier cho đầu ra JSON có trường ``net_quantity``.

Hợp đồng: toàn bộ completion (bỏ whitespace hai đầu) là MỘT object JSON có đúng một khóa
``net_quantity`` với giá trị là số nguyên JSON (không phải bool, float, chuỗi, null).
Từ chối: khóa trùng (json mặc định giữ giá trị sau cùng, nên phải chặn bằng
object_pairs_hook), NaN/Infinity, khóa thừa, completion bị cắt.
"""

import json
import re

_CANONICAL = re.compile(r"0|-?[1-9][0-9]*")


class _Reject(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("duplicate keys")
    return dict(pairs)


def _no_constants(name):
    raise _Reject(f"constant {name}")


def parse_json_answer(text: str) -> int | None:
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                           parse_constant=_no_constants, parse_float=lambda s: float(s))
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != {"net_quantity"}:
        return None
    quantity = value["net_quantity"]
    if type(quantity) is not int:  # loại bool (True là int con) và float
        return None
    return quantity


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    if type(truncated) is not bool or truncated:
        return 0.0
    if not isinstance(answer, str) or _CANONICAL.fullmatch(answer) is None:
        return 0.0
    value = parse_json_answer(text)
    return 1.0 if value is not None and str(value) == answer else 0.0
