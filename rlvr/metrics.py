"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value) -> bool:
    return type(value) is int


def _is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(item, dict) for item in (a, b, families)):
        raise ValueError("a, b và families phải là dict.")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("Ba dict phải có cùng tập ID và ít nhất một ID.")
    if not all(isinstance(task_id, str) and task_id for task_id in a):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_is_finite_number(a[t]) and _is_finite_number(b[t]) for t in a):
        raise ValueError("Giá trị a và b phải là số hữu hạn.")
    if not all(isinstance(families[t], str) and families[t] for t in a):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")

    ordered_ids = sorted(a)
    delta = {task_id: a[task_id] - b[task_id] for task_id in ordered_ids}
    groups: dict[str, list[str]] = defaultdict(list)
    for task_id in ordered_ids:
        groups[families[task_id]].append(task_id)
    strata = [[delta[task_id] for task_id in groups[family]] for family in sorted(groups)]
    total = len(ordered_ids)

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        draws = []
        for values in strata:
            m = len(values)
            draws.extend(values[rng.randrange(m)] for _ in range(m))
        means.append(math.fsum(draws) / total)
    means.sort()
    lo = means[math.ceil(0.025 * iters) - 1]
    hi = means[math.ceil(0.975 * iters) - 1]
    point = math.fsum(delta[task_id] for task_id in ordered_ids) / total
    return point, lo, hi


_ROW_STR = ("checkpoint", "family", "id")
_ROW_BOOL = ("greedy", "formatted", "truncated")


def _validate_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in _ROW_STR:
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"{key} phải là str khác rỗng.")
    for key in _ROW_BOOL:
        if type(row.get(key)) is not bool:
            raise ValueError(f"{key} phải là bool.")
    if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
        raise ValueError("sample_idx phải là int không âm.")
    if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1.")
    if not _is_int(row.get("length")) or row["length"] < 0:
        raise ValueError("length phải là int không âm.")


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)


def _block(rows: list[dict], k_list) -> dict:
    """Các khóa số cho một tập dòng (một checkpoint, hoặc một họ trong checkpoint)."""
    by_id: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_id[row["id"]].append(row)
    ids = sorted(by_id)
    out: dict = {}
    for k in k_list:
        scores = []
        for task_id in ids:
            sampled = [row for row in by_id[task_id] if not row["greedy"]]
            scores.append(pass_at_k(len(sampled), sum(row["correct"] for row in sampled), k))
        out[f"pass_at_{k}"] = _mean(scores)
    out["greedy_accuracy"] = _mean(float(row["correct"]) for row in rows if row["greedy"])
    out["format_rate"] = _mean(float(row["formatted"]) for row in rows)
    out["truncation_rate"] = _mean(float(row["truncated"]) for row in rows)
    out["mean_length"] = _mean(float(row["length"]) for row in rows)
    return out


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, (str, bytes)):
        raise ValueError("k_list phải là dãy int dương.")
    try:
        k_values = list(k_list)
    except TypeError as error:
        raise ValueError("k_list phải là dãy int dương.") from error
    if not all(_is_int(k) and k > 0 for k in k_values) or len(set(k_values)) != len(k_values):
        raise ValueError("k_list phải là dãy int dương không trùng.")
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    pairs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        _validate_row(row)
        pairs[row["checkpoint"], row["id"]].append(row)
    for (checkpoint, task_id), group in pairs.items():
        if len({row["family"] for row in group}) != 1:
            raise ValueError(f"ID {task_id} của {checkpoint} thuộc nhiều họ.")
        indices = [row["sample_idx"] for row in group]
        if len(set(indices)) != len(indices):
            raise ValueError(f"Trùng sample_idx ở {checkpoint} {task_id}.")
        sampled = sum(1 for row in group if not row["greedy"])
        greedy = len(group) - sampled
        if sampled < 1 or greedy != 1:
            raise ValueError(f"{checkpoint} {task_id} cần ít nhất một mẫu thường và đúng một greedy.")
        if any(k > sampled for k in k_values):
            raise ValueError(f"k vượt số mẫu thường ở {checkpoint} {task_id}.")

    by_checkpoint: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_checkpoint[row["checkpoint"]].append(row)
    result = {}
    for checkpoint in sorted(by_checkpoint):
        selected = by_checkpoint[checkpoint]
        summary = _block(selected, k_values)
        by_family: dict[str, list[dict]] = defaultdict(list)
        for row in selected:
            by_family[row["family"]].append(row)
        summary["by_family"] = {family: _block(by_family[family], k_values)
                                for family in sorted(by_family)}
        result[checkpoint] = summary
    return result
