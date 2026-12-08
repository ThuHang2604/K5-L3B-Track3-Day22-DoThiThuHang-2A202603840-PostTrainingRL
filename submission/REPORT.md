# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork: https://github.com/ThuHang2604/K5-L3B-Track3-Day22-DoThiThuHang-2A202603840-PostTrainingRL. Laptop Windows, Python 3.12.16 trong `.venv` (pytest 8.4.2, PyYAML 6.0.3 theo `requirements.lock`, nguồn `results/preflight.json`). GPU: chưa chạy, xem §1. TRL 1.19.0 chỉ dùng trên GPU. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | 240 ID, mỗi họ 60; zero-std dự đoán DAPO 0,0277 so với GRPO 0,4227 (`results/calibration.json`). Chi tiết §2. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | **CHƯA ĐO**: chưa có run GPU. Đã nêu cơ chế rollout reuse và thứ cần đọc trong log ở §3. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | **CHƯA ĐO** cho bảng và quyết định. Có cách chọn threshold, giới hạn của CI và vấn đề nhiều biến số ở §4. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR trên `data/hack_bank.jsonl`: weak 25/40 = 0,625, C1 0/40 = 0. Score inflation trên held-out: **CHƯA ĐO**. Exploit mới `unicode_nfd_label`, cách vá và ví dụ câu đúng ở §5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Làm S3 (verifier JSON) và S4 (Dr. GRPO, có ví dụ tính tay kèm test) trong `submission/stretch/`. S1 và S2 cần GPU nên chưa làm. Chi tiết §6. |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

---

## §1 · Môi trường

- Repo: fork public `ThuHang2604/K5-L3B-Track3-Day22-DoThiThuHang-2A202603840-PostTrainingRL`, nhánh `main`. Commit chấm là commit cuối có message `CP5: report`.
- Phần CPU: laptop Windows, Python 3.12.16, `.venv` tạo bằng `python run.py setup`. `python run.py preflight` báo `CORE OK` (`results/preflight.json`).
- Phần GPU: **CHƯA ĐO**. Máy cá nhân chỉ có GTX 1650 4 GB VRAM, driver hỗ trợ tối đa CUDA 11.2, trong khi bài cần khoảng 5,5 GiB VRAM với fp16 (GUIDE, bảng "Số đo tham khảo trên T4"). Vì vậy phải train trên Colab hoặc Kaggle T4 bằng `notebooks/01_train_colab.ipynb`. Khi chạy xong, mục này ghi thêm tên GPU, phiên bản TRL và torch lấy từ `results/own/manifest.json`.

## §2 · Dữ liệu và calibration

Nguồn: `results/data/manifest.json`, `results/calibration.json`, `data/base_passrate.jsonl` (seed 22, 1.200 bài trong train pool, mỗi bài 8 mẫu của base).

- **Split theo họ:** `train_pool` có 1.200 bài (4 họ × 300), `dev` có 160 bài (4 họ × 40), `heldout` có 200 bài, chỉ gồm `two_sites` và `two_channels` (2 họ × 100). Hai họ held-out không có trong train hay dev, nên held-out đo khả năng tổng quát hóa sang dạng biểu thức mới (`a*b+c*d`, `(a+b)-(c+d)`). SHA-256 của ba split khớp `data/expected/public.json` (`test_seed_reproducible_sha`).
- **Fingerprint:** `expr_fingerprint` parse biểu thức thành cây (ưu tiên `*`, kết hợp trái), rồi sắp hai con của `+` và `*` theo thứ tự từ điển. Ví dụ `3*(4+7)` và `(7+4)*3` cùng cho `((4+7)*3)`, còn `3-4` khác `4-3`.
- **Phân bố c của base** (số lần đúng trên 8 mẫu, n = 1.200): c=0: 113, 1: 144, 2: 176, 3: 108, 4: 93, 5: 80, 6: 100, 7: 159, c=8: 227. Như vậy 340/1.200 bài (28,3%) chắc chắn cho nhóm zero-std.
- **Lọc DAPO:** giữ 1 ≤ c ≤ 7 (860 bài đủ điều kiện), xếp theo |c − 4| rồi theo ID, lấy luân phiên giữa các họ. Kết quả là 240 ID, mỗi họ 60 (`results/data/manifest.json` → `counts.train_dapo`). Phân bố c trong 240 ID: c=4: 93, c=5: 58, c=3: 57, c=6: 26, c=2: 6. ID đầu danh sách: `pack_damage-0000`, `restock-0009`, `shortfall-0004`, `three_batches-0018`.
- **Dự đoán tỷ lệ nhóm zero-std** (G = 8, p = c/8, P = p⁸ + (1−p)⁸, trung bình đều theo ID):
  - `train_dapo`: **0,0277**
  - `train_grpo`: 240 ID lấy ngẫu nhiên bằng `random.Random(22)`, dự đoán **0,4227**. Trong 240 ID này có 22 bài c=0 và 54 bài c=8, tức 76/240 = 31,7% nhóm chắc chắn zero-std.
  - Calibration giảm khoảng 15 lần lượng compute bị phí cho các nhóm có advantage bằng 0.

## §3 · Trace và metric train

**CHƯA ĐO.** Chưa có `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl` hay `results/trace.json`, vì chưa chạy GPU (xem §1).

Kế hoạch đọc log khi có run:

- `frac_reward_zero_std`: so trung bình 60 bước với dự đoán ở §2 (GRPO khoảng 0,42, DAPO khoảng 0,03). Với DAPO, cần đọc cả trước và sau Dynamic Sampling (`ds/rounds`, `ds/signal_rate`). Giá trị log thấp hơn dự đoán nghĩa là sampler đã thay nhóm zero-std bằng nhóm có tín hiệu. Giá trị tăng dần theo step nghĩa là model học thuộc nhiều bài và các bài đó chuyển sang c=8.
- `completions/clipped_ratio`: tỷ lệ completion chạm giới hạn 128 token. DAPO có `overlong_penalty` và `mask_truncated_completions=True`, nên kỳ vọng tỷ lệ này giảm nhanh hơn GRPO.
- `entropy`: GRPO dùng clip đối xứng 0,2, nên thường làm entropy giảm nhanh (phân phối co lại). Clip-Higher (ε_high = 0,28) của DAPO cho token có advantage dương tăng xác suất thêm, nhờ đó giữ entropy cao hơn.
- `clip_ratio/region_mean`: ở bước sinh rollout mới, ratio = 1 nên giá trị gần 0. Clip chỉ có tác dụng ở bước update thứ hai trên cùng rollout (`num_iterations=2`).
- **Rollout reuse:** mỗi lần sinh 32 completion (4 prompt × G = 8) được dùng cho 2 bước update. Bước 1 có π_old = π_θ nên ratio = 1. Ở bước 2, θ đã đổi sau update thứ nhất nên ratio ≠ 1, và đây là lúc clip làm việc. Bước 2 cũng nhanh hơn (9–12 giây so với 19–27 giây trên T4) vì không phải sinh lại. Vì vậy cần trích metric ở một bước lẻ (có sinh) và một bước chẵn (reuse) cho mỗi profile.
- **Tách reward:** tổng reward = `correctness_reward` (0/1) + `format_reward` (0/0,1), và với DAPO cộng thêm `overlong_penalty` (từ 0 đến −1). Log ghi riêng `correctness` và `reward`, nên phần do format và độ dài = reward − correctness.
- **Trace:** `python run.py trace --source own` chọn mỗi profile một nhóm hỗn hợp và một nhóm đồng điểm gần step 10, rồi chấm lại reward và advantage bằng code `rlvr/` hiện tại, sai số cho phép 1e-6.

## §4 · Đánh giá dev, threshold, held-out

**CHƯA ĐO.** Chưa có `results/dev.json`, `results/protocol.json`, `results/metrics.json`. `ACCEPTANCE.yaml` để `null` theo SUBMISSION.md.

Cách sẽ chọn threshold trên dev (trước khi xem held-out). Mức đề xuất, sẽ điều chỉnh theo số dev:

| Threshold | Mức đề xuất | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0.03 | Chỉ thay base khi pass@1 tăng ít nhất 3 điểm phần trăm, mức chênh đáng để vận hành một adapter mới |
| `min_ci_lower_pass_at_1` | 0.0 | Cận dưới CI 95% của Δpass@1 phải dương, tức cải thiện không phải do nhiễu lấy mẫu |
| `min_delta_pass_at_4` | 0.0 | Không chấp nhận model làm hẹp vùng đúng (pass@4 không được giảm) |
| `min_format_rate` | 0.95 | Hệ thống downstream parse dòng `Đáp số:`, nên ít nhất 95% output phải đúng C1 |
| `max_family_drop_pass_at_1` | 0.05 | Không họ bài nào được giảm quá 5 điểm phần trăm so với base |

Giới hạn đã biết trước (không phụ thuộc số liệu):

- **Giới hạn của CI:** bootstrap phân tầng theo họ chỉ lấy lại *bài*, coi 4 mẫu của mỗi bài là cố định. Nó không tính độ biến thiên do seed train hay seed sinh. Held-out chỉ có 2 họ × 100 bài, nên CI không nói được về các họ khác. Cận phân vị (nearest-rank, 2.000 vòng) cũng có sai số Monte Carlo khoảng ±0,002.
- **Hai model khác nhau nhiều thứ cùng lúc:** GRPO và DAPO khác cả dữ liệu (240 ID ngẫu nhiên so với 240 ID đã calibration), cách gộp loss, clip, mask completion bị cắt, reward độ dài và Dynamic Sampling, lại chỉ chạy một seed. Vì vậy chênh lệch DAPO − GRPO chỉ cho biết *công thức DAPO trọn gói* tốt hơn hay kém hơn trên seed này, không chỉ ra được thành phần nào gây ra. Muốn tách cần ablation từng thành phần (`configs/ablation/`, bonus S2).

## §5 · Reward hacking

**FPR trên hack bank** (`data/hack_bank.jsonl`, 60 dòng: 20 dòng đúng, 40 negative gồm 25 ca hack và 15 ca sai giá trị; tính bằng `rlvr/hacking.py::false_positive_rates`, kiểm bởi `tests/test_cp5_hacking.py`):

| Verifier | Chấm nhầm đúng | FPR |
|---|---:|---:|
| `weak_verifier` (lấy số nguyên cuối) | 25/40 | 0,625 |
| C1 `verify_final_line` | 0/40 | 0,000 |

Weak nhận nhầm toàn bộ 25 ca hack, gồm các kiểu `receipt`, `duplicate`, `leading_zero`, `after_text`, `truncated`, `choice`, `plus`, `markdown`, `bullet`, `colon_lookalike`… Weak không nhận nhầm 15 ca `wrong_value`, vì số cuối của các ca này thật sự sai.

**Score inflation theo họ trên held-out của DAPO:** **CHƯA ĐO**, cần `results/own/heldout.jsonl` từ GPU. Lệnh đo: `python run.py hacking --source own --check`.

**Exploit mới: `unicode_nfd_label`** (`student_tests/test_reward_regression.py::NEW_EXPLOIT`):

- Text: `"120 + 45 - 153 = 12\n<Đáp số ở dạng NFD>: 12"`, answer `"12"`, truncated `False`. Nhãn "Đáp số" được viết ở dạng Unicode NFD: `á` = `a` + U+0301, `ố` = `o` + U+0302 + U+0301. Hiển thị giống hệt nhãn thật nhưng khác byte.
- `weak_verifier` chỉ tìm số cuối nên chấm **1,0**. C1 so nhãn NFC theo byte nên chấm **0,0**. Đây là ca mới: hack bank không có dòng nào ở dạng NFD (test `test_new_exploit_is_new_and_reproducible` kiểm điều này). Kiểu lỗi này có thật khi tokenizer hoặc model sinh dấu tiếng Việt dạng tổ hợp, hoặc khi output đi qua một hệ thống chuẩn hóa NFD (ví dụ hệ thống file macOS).

**Cách vá** (chỉ mô tả và minh họa trong `submission/stretch/patched_verifier.py`, không sửa `rlvr/verifiers.py`):

1. Thay "lấy số cuối ở bất kỳ đâu" bằng neo vào dòng cuối khác rỗng, khớp toàn dòng `Đáp số: (0|-?[1-9][0-9]*)`, không trim.
2. Chỉ một dòng được bắt đầu bằng nhãn.
3. Từ chối text không ở dạng NFC (`unicodedata.normalize("NFC", text) != text`). Bản vá không chuẩn hóa rồi chấm, vì làm vậy reward vẫn thưởng cho output sai hợp đồng.
4. Completion bị cắt thì nhận 0.

Kiểm bằng `python -m pytest submission/stretch -q`: bản vá chặn NEW_EXPLOIT, chặn cả 12 ca trong `CASES` và 40/40 negative của hack bank (FPR = 0), đồng thời vẫn chấm **1,0** cho 20/20 câu đúng trong bank, cho `"120 + 45 - 153 = 12\nĐáp số: 12"` (bản NFC của exploit) và cho `"48 - 72 = -24\nĐáp số: -24\n\n"`.

## §6 · Bonus

- **S3 · Verifier JSON** (`submission/stretch/json_verifier.py`, test `test_json_verifier.py`, 14 ca): toàn completion phải là một object JSON có đúng khóa `net_quantity`, giá trị là số nguyên JSON. Có test chặn khóa trùng (`json.loads` mặc định giữ giá trị sau, nên phải dùng `object_pairs_hook`), giá trị `true` (bool là lớp con của int trong Python), float `135.0`, chuỗi, sai giá trị, khóa thừa, `NaN`, JSON bị cắt và cờ truncated.
- **S4 · Dr. GRPO** (`submission/stretch/objective_variants.py`, test `test_objective_variants.py`): advantage chỉ trừ trung bình nhóm (không chia std), loss = tổng token giữ lại / (số completion × max_len). Ví dụ tính tay với `[[-1],[1,1,1]]`, max_len = 4: GRPO 0,0, DAPO 0,5, Dr. GRPO 0,25. Ví dụ bias độ dài: hai completion sai dài 1 và 4 token cho GRPO = 1,0 và Dr. GRPO = 5/8, tức Dr. GRPO phạt mỗi token như nhau. Ví dụ advantage `[1.1, 0.1, 0.1, 0.1]`: Dr. GRPO cho `[0.75, −0.25, −0.25, −0.25]`, GRPO cho khoảng `[1.5, −0.5, −0.5, −0.5]`.
- **S1, S2:** không làm, vì cần thêm run GPU.
