"""Split tasks and calibrate offline group sampling."""

import json
import math

_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}
_ASCII_DIGITS = "0123456789"
_WHITESPACE_OK = " \t\r\n\f\v"


def _is_int(value) -> bool:
    return type(value) is int


def _is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


# ---------------------------------------------------------------------------
# Fingerprint: tokenizer + recursive-descent parser (stdlib only)
# ---------------------------------------------------------------------------

def _tokenize(expr: str) -> list[tuple[str, object]]:
    """Tách expr thành token ("num", int) hoặc ("op", ký tự).

    Dấu trừ một ngôi chỉ hợp lệ khi đứng ở vị trí toán hạng và liền trước chữ số.
    """
    tokens: list[tuple[str, object]] = []
    i, n = 0, len(expr)
    expect_operand = True
    while i < n:
        ch = expr[i]
        if ch in _WHITESPACE_OK:
            i += 1
            continue
        if ch in _ASCII_DIGITS or (ch == "-" and expect_operand):
            start = i
            if ch == "-":
                i += 1
                if i >= n or expr[i] not in _ASCII_DIGITS:
                    raise ValueError("Dấu âm phải đứng liền trước một literal số nguyên.")
            while i < n and expr[i] in _ASCII_DIGITS:
                i += 1
            if not expect_operand:
                raise ValueError("Thiếu toán tử giữa hai literal.")
            tokens.append(("num", int(expr[start:i])))
            expect_operand = False
            continue
        if ch in "+-*":
            if expect_operand:
                raise ValueError("Toán tử nhị phân thiếu toán hạng trái.")
            tokens.append(("op", ch))
            expect_operand = True
            i += 1
            continue
        if ch == "(":
            if not expect_operand:
                raise ValueError("Thiếu toán tử trước dấu mở ngoặc.")
            tokens.append(("op", ch))
            i += 1
            continue
        if ch == ")":
            if expect_operand:
                raise ValueError("Ngoặc đóng ở vị trí cần toán hạng.")
            tokens.append(("op", ch))
            i += 1
            continue
        raise ValueError(f"Ký tự ngoài miền biểu thức: {ch!r}")
    return tokens


class _Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self):
        token = self.peek()
        if token is None:
            raise ValueError("Biểu thức kết thúc đột ngột.")
        self.pos += 1
        return token

    def parse(self):
        if not self.tokens:
            raise ValueError("Biểu thức rỗng.")
        node = self.expr()
        if self.peek() is not None:
            raise ValueError("Còn token thừa sau biểu thức.")
        return node

    def expr(self):  # expr := term (("+" | "-") term)*   (kết hợp trái)
        node = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.take()[1]
            node = (op, node, self.term())
        return node

    def term(self):  # term := atom ("*" atom)*
        node = self.atom()
        while self.peek() == ("op", "*"):
            self.take()
            node = ("*", node, self.atom())
        return node

    def atom(self):  # atom := num | "(" expr ")"
        kind, value = self.take()
        if kind == "num":
            return value
        if value == "(":
            node = self.expr()
            if self.take() != ("op", ")"):
                raise ValueError("Thiếu dấu đóng ngoặc.")
            return node
        raise ValueError("Cần một literal hoặc dấu mở ngoặc.")


def _canonical(node) -> str:
    if isinstance(node, int):
        return str(int(node))
    op, left, right = node
    a, b = _canonical(left), _canonical(right)
    if op in ("+", "*") and b < a:
        a, b = b, a
    return f"({a}{op}{b})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    tree = _Parser(_tokenize(expr)).parse()
    return _canonical(tree)


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def _validate_task_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in ("id", "family"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"Trường {key} phải là str khác rỗng.")
    if not isinstance(row.get("expr"), str):
        raise ValueError("Trường expr phải là str.")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not prompt or not all(
        isinstance(message, dict) and isinstance(message.get("content"), str)
        and isinstance(message.get("role", ""), str)
        for message in prompt
    ):
        raise ValueError("Trường prompt phải là danh sách message có content kiểu str.")
    if row.get("split") not in _SPLITS:
        raise ValueError("Trường split phải là train_pool, dev hoặc heldout.")


def _canonical_json(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    from .prompting import prompt_hash

    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    if isinstance(heldout_families, str):
        raise ValueError("heldout_families phải là dãy tên họ, không phải một chuỗi.")
    try:
        held = set(heldout_families)
    except TypeError as error:
        raise ValueError("heldout_families phải là dãy tên họ.") from error
    if not all(isinstance(name, str) and name for name in held):
        raise ValueError("Tên họ held-out phải là str khác rỗng.")

    prepared = []
    for row in rows:
        _validate_task_row(row)
        if row["family"] in held:
            target = "heldout"
        elif row["split"] in ("train_pool", "dev"):
            target = row["split"]
        else:
            raise ValueError(f"Họ {row['family']} không thuộc held-out nhưng có split heldout.")
        fingerprint = expr_fingerprint(row["expr"])  # ValueError nếu sai cú pháp
        digest = prompt_hash(row["prompt"])
        prepared.append(((row["id"], _SPLIT_PRIORITY[target], _canonical_json(row)),
                         target, digest, fingerprint, row))

    prepared.sort(key=lambda item: item[0])
    seen_ids, seen_prompts, seen_fingerprints = set(), set(), set()
    out: dict[str, list[dict]] = {name: [] for name in _SPLITS}
    for _, target, digest, fingerprint, row in prepared:
        if row["id"] in seen_ids or digest in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(digest)
        seen_fingerprints.add(fingerprint)
        out[target].append(dict(row))
    return out


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def _validate_G(G) -> None:
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_number(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    _validate_G(G)
    if p == 0 or p == 1 or G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _passrate_index(passrates) -> dict[str, dict]:
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là list.")
    by_id: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        task_id, family, c = row.get("id"), row.get("family"), row.get("c")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str khác rỗng.")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c phải là int từ 0 đến 8: {task_id}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n phải bằng 8: {task_id}")
        if task_id in by_id:
            raise ValueError(f"ID trùng: {task_id}")
        by_id[task_id] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8 (int).")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")
    by_id = _passrate_index(passrates)
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    cursors = {family: 0 for family in queues}
    selected: list[str] = []
    while len(selected) < n:
        for family in sorted(queues):
            if cursors[family] < len(queues[family]):
                selected.append(queues[family][cursors[family]])
                cursors[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    _validate_G(G)
    by_id = _passrate_index(passrates)
    if not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là list.")
    if not all(isinstance(task_id, str) for task_id in ids):
        raise ValueError("Mỗi ID phải là str.")
    if len(set(ids)) != len(ids):
        raise ValueError("Danh sách ID có phần tử lặp.")
    missing = [task_id for task_id in ids if task_id not in by_id]
    if missing:
        raise ValueError(f"Thiếu passrate cho ID: {missing[:3]}")
    if not ids:
        return 0.0
    total = math.fsum(zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids)
    return total / len(ids)
