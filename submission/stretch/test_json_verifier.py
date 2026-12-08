import pytest

from submission.stretch.json_verifier import parse_json_answer, verify_json


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity": -24}\n', "-24"),
    ('{"net_quantity":0}', "0"),
])
def test_valid_json_accepted(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 9, "net_quantity": 135}', "135"),   # khóa trùng: json.loads giữ 135
    ('{"net_quantity": true}', "1"),                        # bool là int con trong Python
    ('{"net_quantity": 135.0}', "135"),                     # float
    ('{"net_quantity": "135"}', "135"),                     # chuỗi
    ('{"net_quantity": 136}', "135"),                       # sai giá trị
    ('{"net_quantity": 135, "note": 1}', "135"),            # khóa thừa
    ('[135]', "135"),                                       # không phải object
    ('{"net_quantity": NaN}', "0"),                         # hằng không chuẩn JSON
    ('Đáp số: 135', "135"),                                 # không phải JSON
    ('{"net_quantity": 135', "135"),                        # JSON bị cắt
])
def test_invalid_json_rejected(text, answer):
    assert verify_json(text, answer) == 0.0


def test_duplicate_keys_parse_none_and_truncated_flag():
    assert parse_json_answer('{"net_quantity": 1, "net_quantity": 1}') is None
    assert verify_json('{"net_quantity": 135}', "135", truncated=True) == 0.0
