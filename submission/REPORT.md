# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork: https://github.com/ThuHang2604/K5-L3B-Track3-Day22-DoThiThuHang-2A202603840-PostTrainingRL. Commit đánh giá held-out `69ae95f` (`CP4: evaluate heldout`). CPU: Python 3.12.16 (`results/preflight.json`). GPU: train GRPO/DAPO và sinh dev trên Google Colab (Tesla T4, Python 3.13.16, torch 2.14.1+cu130); sinh held-out trên Kaggle (Tesla T4, dùng 1 GPU; Python 3.13.16, torch 2.11.0+cu130). Cả hai: TRL 1.19.0, transformers 5.24.1 (`results/own/manifest.json`). |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | 240 ID, mỗi họ 60; zero-std dự đoán DAPO 0,0277 so với GRPO 0,4227 (`results/calibration.json`). Chi tiết §2. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Trung bình `frac_reward_zero_std` 60 step: GRPO 0,625 (dự đoán 0,4227), DAPO 0,694 (dự đoán 0,0277). 5 step đầu: 0,35 và 0,025. Model học nhanh nên nhóm đồng điểm (gần như toàn đúng) chiếm đa số về cuối. Bảng metric, Dynamic Sampling và trace ở §3. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Held-out pass@1: base 0,5325, GRPO 0,9588, DAPO 0,9788 (200 bài × 4 mẫu). DAPO − GRPO +0,020, CI 95% [0,006; 0,035]. Quyết định **`ACCEPT_DAPO`** (`results/metrics.json`). Chi tiết §4. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR trên `data/hack_bank.jsonl`: weak 25/40 = 0,625, C1 0/40 = 0. Score inflation của DAPO trên held-out: 0,0 ở cả `two_channels` và `two_sites` (`results/hacking.json`). Exploit mới `unicode_nfd_label`, cách vá và ví dụ câu đúng ở §5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Làm S3 (verifier JSON) và S4 (Dr. GRPO, có ví dụ tính tay kèm test) trong `submission/stretch/`. S1 và S2 cần GPU nên chưa làm. Chi tiết §6. |

Mỗi kết quả định lượng bên dưới ghi nguồn, đơn vị và mẫu số.

---

## §1 · Môi trường

- Repo: fork public `ThuHang2604/K5-L3B-Track3-Day22-DoThiThuHang-2A202603840-PostTrainingRL`, nhánh `main`. Commit chấm là commit cuối cùng trên nhánh main trước hạn nộp.
- Phần CPU: laptop Windows, Python 3.12.16, `.venv` tạo bằng `python run.py setup`. `python run.py preflight` báo `CORE OK` (`results/preflight.json`).
- Train GRPO/DAPO và sinh dev: Google Colab, Tesla T4 (fp16), Python 3.13.16, torch 2.14.1+cu130 (`results/own/manifest.json` → `train.*.hardware`, `generate.dev.hardware`).
- Sinh held-out: Kaggle, Tesla T4 (fp16), Python 3.13.16, torch 2.11.0+cu130 (`generate.heldout.hardware`), do Colab hết GPU. Máy Kaggle chọn T4 x2 nhưng chỉ dùng 1 GPU (`CUDA_VISIBLE_DEVICES=0`).
- Chung cho cả hai môi trường: TRL 1.19.0, transformers 5.24.1, peft 0.22.0, datasets 5.2.0, accelerate 1.16.0. Máy cá nhân chỉ có GTX 1650 4 GB VRAM nên không dùng để train.
- torch khác nhau giữa dev và held-out vì hai nền tảng khác nhau. Ba checkpoint trên held-out được sinh trong cùng một phiên, nên so sánh giữa chúng không bị lệch môi trường.
- Thời gian train 60 step: GRPO 977 giây, DAPO 1.346 giây (`train.*.wall_seconds`).
- Commit đánh giá held-out: `69ae95f` (`CP4: evaluate heldout`), sau commit `CP4: lock protocol` (`4cee133`).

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

Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl` (60 step, 30 lần sinh có log), `results/own/*_rollouts.jsonl`, `results/own/manifest.json`, `results/trace.json`. Step lẻ sinh rollout mới, step chẵn dùng lại. Ở step chẵn, `frac_reward_zero_std`, `clipped_ratio`, `correctness` và `reward` là của cùng rollout với step lẻ ngay trước; `entropy` và `clip_ratio` được đo lại.

**GRPO**

| step | rollout | zero_std | clipped_ratio | entropy | clip_ratio/region_mean | correctness | reward |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | mới | 0,25 | 0 | 0,095 | 0 | 0,563 | 0,663 |
| 2 | dùng lại | 0,25 | 0 | 0,095 | 0 | 0,563 | 0,663 |
| 9 | mới | 0,50 | 0 | 0,114 | 0 | 0,844 | 0,941 |
| 10 | dùng lại | 0,50 | 0 | 0,111 | 0,012 | 0,844 | 0,941 |
| 30 | dùng lại | 0,75 | 0 | 0,178 | 0 | 0,969 | 1,069 |
| 60 | dùng lại | 1,00 | 0 | 0,110 | 0 | 1,000 | 1,100 |

**DAPO** (`correctness` và `reward` trong log là của vòng sinh cuối trong step đó)

| step | rollout | zero_std | clipped_ratio | entropy | clip_ratio/region_mean | correctness | reward | ds/rounds | ds/signal_rate |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | mới | 0,00 | 0 | 0,138 | 0 | 0,656 | 0,756 | 1 | 1,0 |
| 2 | dùng lại | 0,00 | 0 | 0,138 | 0 | 0,656 | 0,756 | – | – |
| 9 | mới | 0,50 | 0 | 0,171 | 0 | 0,563 | 0,663 | 3 | 1,0 |
| 10 | dùng lại | 0,50 | 0 | 0,168 | 0,017 | 0,563 | 0,663 | – | – |
| 29 | mới | 1,00 | 0 | 0,012 | 0 | 1,000 | 1,100 | 3 | 0,0 |
| 60 | dùng lại | 1,00 | 0 | 0,021 | 0 | 1,000 | 1,100 | – | – |

**`frac_reward_zero_std` so với dự đoán**

| | dự đoán (§2) | TB 5 step đầu | step 1–20 | step 21–40 | step 41–60 | TB 60 step |
|---|---:|---:|---:|---:|---:|---:|
| GRPO | 0,4227 | 0,350 | 0,375 | 0,725 | 0,775 | 0,625 |
| DAPO | 0,0277 | 0,025 | 0,222 | 0,894 | 0,967 | 0,694 |

- Dự đoán tính từ pass rate của **base**, nên chỉ đúng ở đầu run (0,025 so với 0,028 của DAPO). Khi model học được, các bài chuyển sang đúng cả 8 mẫu: 74/75 nhóm zero-std của GRPO và 229/230 của DAPO là toàn đúng.
- Với DAPO, giá trị log là trung bình theo từng vòng sinh, **trước** khi Dynamic Sampling lọc (tính lại từ `dapo_rollouts.jsonl` khớp log). Trong batch thực sự dùng để update, 67/120 nhóm (0,558) là nhóm zero-std được bù vào (`train.dapo.dynamic_sampling` → `filled`), so với 75/120 (0,625) của GRPO.
- Dynamic Sampling: trung bình 2,67 vòng mỗi lần sinh, `ds/signal_rate` trung bình 0,44, sinh 283 nhóm để lấp 120 chỗ (khoảng 2,4 lần). Số nhóm phải bù tăng dần: 2/40, 29/40, 36/40 qua ba phần ba của run. Ở step 29 và 59, cả batch không có tín hiệu (`signal_rate` 0,0), tức tốn 3 vòng sinh mà gradient bằng 0.
- Vì vậy lập luận ban đầu "DAPO giữ zero-std thấp" chỉ đúng ở giai đoạn đầu. Pool 240 bài đã bão hòa trước step 60.

**Các metric khác**

- `completions/clipped_ratio`: trung bình 0,0052 (GRPO) và 0,0014 (DAPO), gần như luôn bằng 0. Run này không kiểm được tác dụng của phạt độ dài: chỉ 5/960 rollout GRPO và 1/2.264 rollout DAPO bị cắt.
- `entropy`: TB 5 step cuối là 0,059 (GRPO) và 0,026 (DAPO). Điều này **ngược** với kỳ vọng Clip-Higher giữ entropy cao hơn. Run không tách được nguyên nhân (dữ liệu, mask, cách gộp loss cũng khác).
- `clip_ratio/region_mean`: bằng 0 ở mọi step sinh mới; TB trên step dùng lại là 0,0035 (GRPO) và 0,0044 (DAPO). Đúng với **rollout reuse**: ở step đầu π_old = π_θ nên ratio = 1; sau một update θ đã đổi, clip mới có việc làm. `step_time` TB: GRPO 21,5 giây (sinh mới) và 9,6 giây (dùng lại); DAPO 34,4 và 9,2 giây, phần chênh là các vòng sinh thêm.

**Tách reward.** `reward − correctness` là phần format cộng overlong. TB 5 step đầu → 5 step cuối: GRPO correctness 0,588 → 0,994, phần còn lại 0,099 → 0,100; DAPO correctness 0,463 → 1,000, phần còn lại 0,099 → 0,100. Trên mọi rollout DAPO, `overlong_penalty` trung bình −0,0004. Reward tăng gần như hoàn toàn nhờ correctness, vì format đã gần đủ ngay từ đầu.

**Trace** (`results/trace.json`, chấm lại bằng code `rlvr/`, cả hai profile ở rollout step 9):

| profile | nhóm | ID | correctness 8 mẫu | advantage |
|---|---|---|---|---|
| GRPO | hỗn hợp | `restock-0222` | 5/8 đúng | +0,724 (đúng), −1,207 (sai) |
| GRPO | đồng điểm | `pack_damage-0116` | 8/8 đúng | tất cả 0 |
| DAPO | hỗn hợp | `restock-0200` | 4/8 đúng | +0,935 (đúng), −0,935 (sai) |
| DAPO | đồng điểm | `restock-0205` | 8/8 đúng | tất cả 0 |

Ví dụ trong `restock-0200` (đáp án −206): mẫu đúng ghi `513 + 252 - 971 = -206`, mẫu sai ghi `= -196`. Cả hai đều đúng format nên reward là 1,1 và 0,1.

## §4 · Đánh giá dev, threshold, held-out

**Dev** (160 bài, 4 họ như train, 4 mẫu + 1 greedy mỗi bài; `results/dev.json`):

| checkpoint | pass@1 | pass@4 | greedy_accuracy | format_rate | truncation_rate | mean_length (token) |
|---|---:|---:|---:|---:|---:|---:|
| base | 0,5547 | 0,8125 | 0,5438 | 0,9938 | 0,0000 | 30,7 |
| GRPO | 0,9734 | 1,0000 | 1,0000 | 0,9938 | 0,0025 | 49,5 |
| DAPO | 0,9953 | 1,0000 | 1,0000 | 1,0000 | 0,0000 | 38,8 |

Δpass@1 trên dev: GRPO − base +0,419 [0,373; 0,463]; DAPO − base +0,441 [0,397; 0,483].

**Threshold đã khóa** trước khi xem held-out (`ACCEPTANCE.yaml`, `results/protocol.json`). Giữ nguyên mức đề xuất: trên dev `format_rate` của cả ba checkpoint đều ≥ 0,99 nên không có lý do hạ hay nâng.

| Threshold | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0.03 | Chỉ thay base khi pass@1 tăng ít nhất 3 điểm phần trăm, mức chênh đáng để vận hành một adapter mới |
| `min_ci_lower_pass_at_1` | 0.0 | Cận dưới CI 95% của Δpass@1 phải dương |
| `min_delta_pass_at_4` | 0.0 | pass@4 không được giảm |
| `min_format_rate` | 0.95 | Hệ thống downstream parse dòng `Đáp số:` |
| `max_family_drop_pass_at_1` | 0.05 | Không họ bài nào được giảm quá 5 điểm phần trăm so với base |

**Held-out** (200 bài, 2 họ không có trong train/dev; `results/metrics.json`):

| checkpoint | pass@1 | pass@4 | greedy_accuracy | format_rate | truncation_rate | mean_length | pass@1 `two_channels` / `two_sites` |
|---|---:|---:|---:|---:|---:|---:|---|
| base | 0,5325 | 0,860 | 0,560 | 0,996 | 0,001 | 38,9 | 0,360 / 0,705 |
| GRPO | 0,9588 | 0,990 | 0,985 | 0,991 | 0,005 | 59,4 | 0,970 / 0,9475 |
| DAPO | 0,9788 | 0,995 | 0,990 | 1,000 | 0,000 | 50,8 | 0,9825 / 0,975 |

| so sánh | Δpass@1 [lo; hi] | Δpass@4 [lo; hi] |
|---|---|---|
| GRPO − base | +0,426 [0,388; 0,466] | +0,130 [0,085; 0,180] |
| DAPO − base | +0,446 [0,409; 0,484] | +0,135 [0,090; 0,185] |
| DAPO − GRPO | +0,020 [0,006; 0,035] | +0,005 [0,000; 0,015] |

**Quyết định: `ACCEPT_DAPO`.** GRPO và DAPO đều đạt cả năm điều kiện so với base; DAPO được chọn vì có Δpass@1 lớn hơn.

**Lỗi cụ thể theo ID:**

- Từ `failures_by_family`: `two_channels-0000`, checkpoint `base`, `sample_idx` 0, answer `619`, text `836 + 142 - 121 - 238 = 615` / `Đáp số: 615`. Biểu thức lập đúng nhưng cộng trừ sai: 836 + 142 − 121 − 238 = 619.
- Lỗi còn lại ở model được nhận (từ `results/own/heldout.jsonl`): `two_channels-0031`, checkpoint `dapo`, `sample_idx` 0, answer `-82`, text `40 + 35 = 75` / `67 + 90 = 157` / `157 - 75 = 82` / `Đáp số: 82`. Model đảo thứ tự phép trừ (đề hỏi tổng nhập trừ tổng xuất, tức 75 − 157), nên sai dấu. Ba mẫu còn lại và greedy của bài này đúng.

**Ghi chú quy trình:** held-out được sinh hai lần. Zip lần đầu thiếu mục `heldout` trong `manifest.json` nên `eval` từ chối chấm; không metric nào được tính từ tệp đó. Toàn bộ held-out được sinh lại trên Kaggle với cùng protocol đã khóa, và số ở trên là của lần thứ hai.

**Giới hạn của CI:** bootstrap phân tầng theo họ chỉ lấy lại *bài*, coi 4 mẫu của mỗi bài là cố định. Nó không tính độ biến thiên do seed train hay seed sinh. Held-out chỉ có 2 họ × 100 bài, cùng kiểu số học với train, nên CI không nói được về các họ khác. Cận dưới của DAPO − GRPO (0,006) rất gần 0, và cả hai model đã gần trần điểm.

**Hai model khác nhau nhiều thứ cùng lúc:** GRPO và DAPO khác cả dữ liệu (240 ID ngẫu nhiên so với 240 ID đã calibration), cách gộp loss, clip, mask completion bị cắt, reward độ dài và Dynamic Sampling, lại chỉ chạy một seed. DAPO còn sinh nhiều rollout hơn (2.264 so với 960). Vì vậy chênh lệch chỉ cho biết *công thức DAPO trọn gói* nhỉnh hơn trên seed này, không chỉ ra được thành phần nào gây ra. Muốn tách cần ablation từng thành phần (`configs/ablation/`, bonus S2).

## §5 · Reward hacking

**FPR trên hack bank** (`data/hack_bank.jsonl`, 60 dòng: 20 dòng đúng, 40 negative gồm 25 ca hack và 15 ca sai giá trị; tính bằng `rlvr/hacking.py::false_positive_rates`, kiểm bởi `tests/test_cp5_hacking.py`):

| Verifier | Chấm nhầm đúng | FPR |
|---|---:|---:|
| `weak_verifier` (lấy số nguyên cuối) | 25/40 | 0,625 |
| C1 `verify_final_line` | 0/40 | 0,000 |

Weak nhận nhầm toàn bộ 25 ca hack, gồm các kiểu `receipt`, `duplicate`, `leading_zero`, `after_text`, `truncated`, `choice`, `plus`, `markdown`, `bullet`, `colon_lookalike`… Weak không nhận nhầm 15 ca `wrong_value`, vì số cuối của các ca này thật sự sai.

**Score inflation theo họ trên held-out của DAPO** (`results/hacking.json` → `inflation_by_family`; pass@1 chấm weak trừ pass@1 chấm C1, mẫu không greedy, 100 bài mỗi họ): `two_channels` **0,0**, `two_sites` **0,0**. Model này train bằng reward C1 nên không học cách khai thác verifier yếu; con số 0 không có nghĩa verifier yếu an toàn khi dùng để train.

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
