# Bài 3 — Nhận dạng nguyên âm bằng MFCC và HMM

## Thông tin nhóm 4

- **Học phần** · Xử lí tiếng nói
- **Giảng viên** · TS. Ninh Khánh Duy
- **Đề tài** · Phân tích phổ và nhận dạng tiếng nói · Bài 3
- **Bài báo tham khảo** · Ninh Khánh Duy và Nguyễn Bình Thiên, *So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh* (CITA 2021).

| Họ và tên | MSSV | GitHub ID | Bài phụ trách |
|---|---|---|---|
| Châu Văn Luận | 102230305 | [cluan091005](https://github.com/cluan091005) | Bài 1 |
| Nguyễn Đức Khôi Nguyên | 102230309 | [khoinguyen2108-oos](https://github.com/khoinguyen2108-oos) | Bài 3 |
| Nguyễn Thị Như Quỳnh | 102240429 | [Wendynguyen2002](https://github.com/Wendynguyen2002) | Bài 2 và 4 |

Bài này mở rộng nhận dạng nguyên âm bằng cách dùng HMM để học chuỗi đặc trưng MFCC của từng nguyên âm.

## Dữ liệu và mã nguồn

- Train: `data/Dataset_vowels/NguyenAmHuanLuyen-16k/`, 28 người, 140 file.
- Test: `data/Dataset_vowels/NguyenAmKiemThu-16k/`, 14 người, 70 file.
- Mỗi người có các file `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`; nhãn đúng lấy từ tên file. Train và test không trùng mã người nói.
- `src/bt3_mfcc_hmm.py`: CV, chọn cấu hình, huấn luyện lại, kiểm thử và xuất kết quả.
- `src/common.py`, `src/features.py`, `src/hmm_utils.py`: đọc âm thanh, phân đoạn, trích xuất đặc trưng, huấn luyện và đánh giá.
- `models/bt3/`: mô hình đã lưu; `results/bt3_mfcc_hmm/`: bảng, hình và dự đoán.

## Cài đặt

Chạy lệnh tại thư mục gốc của nhánh sau khi tải mã nguồn:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Trên Linux/macOS, kích hoạt bằng `source .venv/bin/activate`. Có thể gọi trực tiếp Python trong môi trường ảo nếu không kích hoạt được.

## Chạy chương trình

```bash
python src/bt3_mfcc_hmm.py --jobs 2
```

Lệnh trên chạy đủ 27 cấu hình. `--jobs` giới hạn số tác vụ song song; mặc định `-1` dùng các CPU khả dụng. Chạy thử nhanh:

```bash
python src/bt3_mfcc_hmm.py --quick --jobs 2
```

`--quick` chỉ chạy lưới nhỏ và ghi vào cùng thư mục đầu ra; chạy lại không có `--quick` để tạo kết quả đầy đủ.

## Tiền xử lý

Âm thanh được chuyển mono và resample 16 kHz nếu cần, loại DC và chuẩn hoá biên độ. Dùng STE trên khung 25 ms, bước 10 ms với ngưỡng Otsu để tìm đoạn nguyên âm; gộp khoảng lặng bên trong ngắn hơn 300 ms và bỏ đoạn tiếng nói ngắn hơn 60 ms. HMM dùng chuỗi MFCC của toàn bộ đoạn nguyên âm. MFCC sử dụng Hamming, FFT 512 điểm, 40 bộ lọc Mel và 13 hệ số tĩnh, ghép thêm delta/delta-delta theo cấu hình.

## Phương pháp và kết quả


Mỗi nguyên âm được biểu diễn bởi một HMM trái-phải với hiệp phương sai đường chéo. Tham số được khởi tạo bằng cách chia đều chuỗi theo trạng thái, sau đó huấn luyện bằng EM (Baum–Welch). Khi có nhiều Gaussian mỗi trạng thái, K-means chỉ được dùng để khởi tạo các thành phần Gaussian; mô hình nhận dạng vẫn là HMM.

### Siêu tham số và lựa chọn mô hình

- N_MFCC ∈ {13, 26, 39}: MFCC tĩnh; MFCC + Δ; MFCC + Δ + ΔΔ.
- nStates ∈ {3, 4, 5}: số trạng thái HMM.
- nMixes ∈ {1, 2, 3}: số Gaussian mỗi trạng thái.
- Thực hiện 4-fold CV theo người nói trên 28 người train, mỗi fold giữ lại 7 người để validation, tổng cộng 27 cấu hình.
- Chọn cấu hình có CV cao nhất; khi bằng nhau, ưu tiên tích nStates × nMixes nhỏ hơn rồi N_MFCC nhỏ hơn.
- Huấn luyện lại cấu hình được chọn trên toàn bộ 140 file train, sau đó đánh giá trên 70 file test.
- Nhãn dự đoán là nhãn của HMM có log-likelihood `log P(O | λ)` lớn nhất.

Bảng accuracy CV (%), gộp đủ 27 cấu hình:

| nStates | nMixes | MFCC 13 | MFCC 26 | MFCC 39 |
|---:|---:|---:|---:|---:|
| 3 | 1 | 87.14 | 91.43 | 88.57 |
| 3 | 2 | 87.14 | 94.29 | 94.29 |
| 3 | 3 | 85.71 | 93.57 | 91.43 |
| 4 | 1 | 90.71 | 93.57 | 91.43 |
| 4 | 2 | 89.29 | 94.29 | 90.71 |
| 4 | 3 | 87.14 | 93.57 | 94.29 |
| 5 | 1 | 91.43 | 93.57 | 93.57 |
| 5 | 2 | 86.43 | 94.29 | 91.43 |
| 5 | 3 | 88.57 | 94.29 | 91.43 |

**Cấu hình được chọn:** MFCC 26 chiều, 3 trạng thái, 2 Gaussian/trạng thái; CV **94,29% ± 2,33** (trung bình ± độ lệch chuẩn giữa các fold). Accuracy test: **97,14%**, đúng **68/70 file**.

Hai lỗi trên tập test: `35MMQ/a.wav` được dự đoán thành `/o/` và `42FQT/i.wav` được dự đoán thành `/u/`. Các nguyên âm `/e/`, `/o/`, `/u/` đều được nhận dạng đúng 14/14 file.

**Đầu ra:**

- `grid_cv_and_test.csv`: kết quả CV và test của các cấu hình; việc chọn mô hình trong code dựa trên CV.
- `predictions_test_best.csv`: nhãn đúng, nhãn dự đoán, Đúng/Sai và log-likelihood theo từng nguyên âm.
- `confusion_best.png`: ma trận nhầm lẫn của mô hình được chọn.
- `loglikelihood_EM.png`: biến thiên log-likelihood qua các vòng EM của 5 HMM.
- `viterbi/` và `viterbi_samples.csv`: trực quan hoá và lưu chuỗi trạng thái tối ưu của HMM dự đoán thắng trên 5 mẫu test ngẫu nhiên, seed 2026.
- `models/bt3/best_models.pkl`: mô hình sau khi huấn luyện lại.

Chi tiết: [Báo cáo Bài 3](results/bt3_mfcc_hmm/summary.md).

![Ma trận nhầm lẫn Bài 3](results/bt3_mfcc_hmm/confusion_best.png)

![Hội tụ EM của 5 HMM nguyên âm](results/bt3_mfcc_hmm/loglikelihood_EM.png)

![Ví dụ chuỗi trạng thái Viterbi Bài 3](results/bt3_mfcc_hmm/viterbi/viterbi_1_34MQP_a.png)

## Lưu ý về phiên bản hiện tại

Các số liệu lấy từ kết quả đã lưu, chưa huấn luyện lại khi viết README. Code hiện còn cơ chế bỏ qua lỗi fit và fallback giảm nMixes; cần sửa và chạy lại trước khi xác nhận tái lập đầy đủ bảng thí nghiệm. Hình confusion matrix hiện chỉ highlight cặp nhầm đầu tiên khi đồng hạng; `/a/ → /o/` và `/i/ → /u/` cùng nhầm 1 lần.

## Tài liệu tham khảo

- Ninh Khánh Duy, Nguyễn Bình Thiên, *So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh*, CITA 2021.
- L. R. Rabiner, *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*, Proceedings of the IEEE, 1989.
- [Mã nguồn HMM được ghi nhận trong phần cài đặt](https://github.com/tunghia1890/101_HMMSpeechRecognition).
