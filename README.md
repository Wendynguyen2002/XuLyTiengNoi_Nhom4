# Bài 2 — Nhận dạng 5 nguyên âm bằng MFCC và K-means

## Thông tin nhóm 4

- **Học phần** · Xử lí tiếng nói
- **Giảng viên** · TS. Ninh Khánh Duy
- **Đề tài** · Phân tích phổ và nhận dạng tiếng nói · Bài 2
- **Tài liệu tham khảo** · Slide Chapter 6 (phân đoạn tiếng nói/khoảng lặng); CITA 2021 mục 3.1, Hình 2 (trích đặc trưng MFCC); slide CMU 16–49 (MFCC, K-means).

| Họ và tên | MSSV | GitHub ID | Bài phụ trách |
|---|---|---|---|
| Châu Văn Luận | 102230305 | [cluan091005](https://github.com/cluan091005) | Bài 1 |
| Nguyễn Đức Khôi Nguyên | 102230309 | [khoinguyen2108-oos](https://github.com/khoinguyen2108-oos) | Bài 3 và 4 |
| Nguyễn Thị Như Quỳnh | 102240429 | [Wendynguyen2002](https://github.com/Wendynguyen2002) | Bài 2 và 4 |

Mỗi file nguyên âm được biểu diễn bằng một vector MFCC 13 chiều (N_MFCC = 13, cố định theo đề). Bài so sánh hai cách xây mẫu: vector trung bình (Mean) và K-means với K = 2, 3, 4, 5 tâm cho mỗi nguyên âm. Nhận dạng bằng khoảng cách Euclidean tự cài đặt.

## Dữ liệu và cấu trúc

Tập train gồm 28 người nói, mỗi người 5 nguyên âm /a/, /e/, /i/, /o/, /u/, tổng 140 file. Tập test gồm 14 người nói khác, tổng 70 file. Nhãn lấy từ tên file (`a.wav` … `u.wav`); thư mục cha là mã người nói.

```text
.
├── README.md
├── requirements.txt
├── xulytrain.py
├── chaytest.py
├── Dataset_vowels/
│   ├── NguyenAmHuanLuyen-16k/<nguoi_noi>/{a,e,i,o,u}.wav
│   └── NguyenAmKiemThu-16k/<nguoi_noi>/{a,e,i,o,u}.wav
└── results_bt2/
    ├── models.npz
    ├── manifest.json
    ├── train_accuracy.csv
    ├── comparison_train_test.csv
    ├── accuracy_by_K.csv
    ├── predictions.csv
    ├── confusion_matrix.csv
    ├── summary.txt
    └── figures/<cau_hinh_duoc_chon>/presentation/
```

## Cài đặt

Chạy lệnh tại thư mục gốc của nhánh sau khi tải mã nguồn:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Trên Linux/macOS, kích hoạt bằng `source .venv/bin/activate`. Có thể gọi trực tiếp Python trong môi trường ảo nếu không kích hoạt được.

## Huấn luyện và lựa chọn cấu hình

`xulytrain.py` chỉ đọc tập train, không đọc test:

```bash
python xulytrain.py
```

Pipeline:

1. Đọc WAV, chuyển mono 16 kHz, bỏ DC, chuẩn hoá biên độ đỉnh về [−1, 1].
2. Phân đoạn nguyên âm/khoảng lặng bằng năng lượng ngắn hạn. Tính log-STE trên khung 25 ms, bước 10 ms, rồi lấy ngưỡng Otsu trên histogram 100 bin của từng file. Gộp khoảng lặng nội bộ ngắn hơn 300 ms, bỏ đoạn tiếng nói ngắn hơn 60 ms, sau đó giữ đoạn tiếng nói dài nhất làm vùng nguyên âm.
3. Chia vùng nguyên âm thành 3 phần bằng nhau và chỉ lấy **1/3 ở giữa**, là vùng ổn định của nguyên âm.
4. Trích MFCC trên vùng ổn định qua các bước: tiền nhấn mạnh → chia khung → cửa sổ Hamming → FFT 512 → 40 bộ lọc Mel → log → DCT-II. Giữ **13 hệ số c0..c12** cho mỗi khung, không dùng Δ và ΔΔ.
5. Lấy trung bình các khung trong một file để được 1 vector 13 chiều cho file đó.
6. Xây mẫu cho từng nguyên âm:
   - **Mean (K = 1):** trung bình các vector theo từng người nói, sau đó trung bình đều trên các người nói. Kết quả là 5 vector mẫu.
   - **K-means (K = 2..5):** phân cụm **toàn bộ khung ổn định** của từng nguyên âm. Khởi tạo bằng K-means++, cập nhật bằng vòng lặp Lloyd tự cài đặt; chạy 10 lần khởi tạo, giữ lần có SSE nhỏ nhất. Kết quả là 5K vector mẫu.
7. Nhận dạng: tính vector trung bình 13 chiều của file cần nhận dạng, tính khoảng cách Euclidean (tự cài đặt) đến 5 hoặc 5K mẫu, chọn nhãn của mẫu gần nhất.
8. Khảo sát 14 cấu hình đặc trưng. Mỗi cấu hình chỉ đổi một tham số so với BASE (khung 25 ms, bước 10 ms, không tiền nhấn mạnh, Hamming, FFT 512, 40 Mel, phổ công suất):
   - khung/bước: 20, 25, 30 ms × bước 10, 20 ms;
   - tiền nhấn mạnh α = 0,97;
   - cửa sổ Hann, cửa sổ chữ nhật;
   - FFT 1024, 2048;
   - 26 hoặc 64 bộ lọc Mel;
   - phổ biên độ thay cho phổ công suất.
9. Chọn cấu hình chỉ dựa trên tập train: ưu tiên accuracy của Mean, nếu hoà thì so trung bình accuracy của K = 2..5. Đây là accuracy trên chính tập train, không phải validation.

Tuỳ chọn khác:

```bash
python xulytrain.py --baseline-only
```

`--baseline-only` chỉ chạy cấu hình BASE, bỏ qua khảo sát.

## Kết quả hiện có

Cấu hình được chọn theo train: `B_frame20_hop10`. Khung 20 ms, bước 10 ms, không tiền nhấn mạnh, cửa sổ Hamming, FFT 512, 40 bộ lọc Mel, phổ công suất, MFCC 13 chiều.

Accuracy theo K (cấu hình `B_frame20_hop10`):

| K | Train (%) | Test đúng / 70 | Test (%) |
|---|---:|---:|---:|
| Mean (1) | 89,29 | 62 | 88,57 |
| 2 | 92,14 | 65 | 92,86 |
| 3 | 96,43 | 64 | 91,43 |
| 4 | 97,14 | 66 | **94,29** |
| 5 | 96,43 | 66 | **94,29** |

**Kết quả tốt nhất trong K = 2..5:** K = 4 và K = 5 hoà nhau ở **94,29%** (66/70). Các hình chi tiết và ma trận nhầm lẫn dùng K nhỏ hơn là K = 4. So với Mean (88,57%), K-means tăng 5,71 điểm phần trăm.

Ma trận nhầm lẫn trên tập test, K = 4 (hàng là nhãn đúng, cột là nhãn dự đoán):

| Đúng \ Dự đoán | a | e | i | o | u |
|---|---:|---:|---:|---:|---:|
| **a** | **13** | 0 | 0 | 1 | 0 |
| **e** | 2 | **12** | 0 | 0 | 0 |
| **i** | 0 | 0 | **13** | 0 | 1 |
| **o** | 0 | 0 | 0 | **14** | 0 |
| **u** | 0 | 0 | 0 | 0 | **14** |

/o/ và /u/ đúng toàn bộ. Nhầm nhiều nhất là /e/ → /a/ (2 file).

![Accuracy theo K](results_bt2/figures/B_frame20_hop10/presentation/D03_accuracy_by_K.png)

![Ma trận nhầm lẫn K = 4](results_bt2/figures/B_frame20_hop10/presentation/D04_confusion_K4.png)

![Elbow K-means](results_bt2/figures/B_frame20_hop10/presentation/C08_elbow.png)

## Kiểm thử

Chạy sau khi đã có `results_bt2/` từ bước huấn luyện:

```bash
python chaytest.py
```

Lệnh trên mặc định đọc `Dataset_vowels/NguyenAmKiemThu-16k/`. Có thể chỉ định thư mục khác hoặc chọn file minh hoạ cho các hình A, B, D:

```bash
python chaytest.py --test <thu_muc_test>
python chaytest.py --example 32MTP/a.wav
```

Code dừng nếu người nói của test trùng với train hoặc có file WAV giống hệt train. Code cũng kiểm tra dải K của mô hình. Test không được dùng để chọn lại cấu hình: kết quả test của 13 cấu hình còn lại chỉ để tham khảo (`comparison_train_test.csv`, hình D06).

## Các file đầu ra

| File/thư mục | Nội dung |
|---|---|
| [models.npz](results_bt2/models.npz), [manifest.json](results_bt2/manifest.json) | Mẫu Mean và K-means của mọi cấu hình, cấu hình được chọn, mã băm file train |
| [train_accuracy.csv](results_bt2/train_accuracy.csv) | Accuracy trên train của 14 cấu hình × K = 1..5 |
| [comparison_train_test.csv](results_bt2/comparison_train_test.csv) | Train và test cạnh nhau cho mọi cấu hình |
| [accuracy_by_K.csv](results_bt2/accuracy_by_K.csv) | Số file đúng và accuracy test theo K, MFCC 13 |
| [predictions.csv](results_bt2/predictions.csv) | Dự đoán từng file test (K = 4) |
| [confusion_matrix.csv](results_bt2/confusion_matrix.csv) | Ma trận nhầm lẫn 5 × 5 (K = 4) |
| [summary.txt](results_bt2/summary.txt) | Tổng kết |
| `figures/<cau_hinh>/presentation/` | A01–A05: phân đoạn, 1/3 giữa; B01–B06: các bước MFCC; C01–C08: Mean, K-means, hội tụ, elbow; D01–D06: khoảng cách, accuracy, ma trận nhầm lẫn |

Các số liệu trên lấy từ kết quả đã lưu trong `results_bt2/`.
