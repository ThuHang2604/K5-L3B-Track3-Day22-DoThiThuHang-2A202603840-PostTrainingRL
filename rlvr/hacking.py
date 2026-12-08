"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
import math

from .verifiers import verify_final_line, weak_verifier


def _require(row, key, kind):
    if not isinstance(row, dict) or key not in row or type(row[key]) is not kind:
        raise ValueError(f"Trường {key} phải có và có kiểu {kind.__name__}.")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    for row in rows:
        _require(row, "label", bool)
        _require(row, "truncated", bool)
        _require(row, "text", str)
        _require(row, "answer", str)
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict = sum(1 for row in negatives
                 if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    selected = []
    for row in rows:
        _require(row, "checkpoint", str)
        _require(row, "greedy", bool)
        if row["checkpoint"] == "dapo" and not row["greedy"]:
            for key in ("family", "id", "text", "answer"):
                _require(row, key, str)
            _require(row, "sample_idx", int)
            _require(row, "truncated", bool)
            selected.append(row)
    if not selected:
        return {}

    family_of: dict[str, str] = {}
    seen: set[tuple[str, int]] = set()
    deltas: dict[str, list[float]] = defaultdict(list)
    for row in selected:
        task_id = row["id"]
        if family_of.setdefault(task_id, row["family"]) != row["family"]:
            raise ValueError(f"ID {task_id} thuộc nhiều họ.")
        key = (task_id, row["sample_idx"])
        if key in seen:
            raise ValueError(f"Trùng cặp ID và sample_idx: {key}")
        seen.add(key)
        weak = weak_verifier(row["text"], row["answer"])
        strict = verify_final_line(row["text"], row["answer"], row["truncated"])
        deltas[task_id].append(weak - strict)

    per_family: dict[str, list[float]] = defaultdict(list)
    for task_id in sorted(deltas):
        values = deltas[task_id]
        per_family[family_of[task_id]].append(math.fsum(values) / len(values))
    return {family: math.fsum(values) / len(values) for family, values in sorted(per_family.items())}
