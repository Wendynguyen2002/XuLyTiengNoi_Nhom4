# BT1 - Nhận dạng nguyên âm tiếng Việt bằng đặc trưng phổ FFT

## Thông tin nhóm 4

- **Học phần** · Xử lí tiếng nói
- **Giảng viên** · TS. Ninh Khánh Duy
- **Đề tài** · Phân tích phổ và nhận dạng tiếng nói · Bài 1
- **Bài báo tham khảo** · Ninh Khánh Duy và Nguyễn Bình Thiên, *So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh* (CITA 2021).

| Họ và tên | MSSV | GitHub ID | Bài phụ trách |
|---|---|---|---|
| Châu Văn Luận | 102230305 | [cluan091005](https://github.com/cluan091005) | Bài 1 |
| Nguyễn Đức Khôi Nguyên | 102230309 | [khoinguyen2108-oos](https://github.com/khoinguyen2108-oos) | Bài 3 |
| Nguyễn Thị Như Quỳnh | 102240429 | [Wendynguyen2002](https://github.com/Wendynguyen2002) | Bài 2 và 4 |

## Giới thiệu

Chương trình nhận dạng năm nguyên âm tiếng Việt theo hướng không phụ thuộc người nói. Từ mỗi tệp âm thanh, hệ thống tìm vùng nguyên âm, lấy phần ổn định ở giữa, tính phổ FFT đã chuẩn hóa rồi so sánh với năm vector mẫu được xây dựng từ tập huấn luyện.

**Kết quả trên tập kiểm thử:** 90.00% (63/70 tệp) với cả ba kích thước FFT đã khảo sát: 512, 1024 và 2048. Vì kết quả bằng nhau, báo cáo dùng N_FFT = 512 làm cấu hình đại diện do vector có ít chiều nhất.

## Kết quả minh họa

### Phân đoạn tín hiệu

Ví dụ dạng sóng, năng lượng ngắn hạn và vùng nguyên âm được xác định trong các tệp mẫu:

| Nguyên âm /a/ | Nguyên âm /i/ |
|---|---|
| ![Minh họa phân đoạn nguyên âm a](results/segmentation/01MDA_a.png) | ![Minh họa phân đoạn nguyên âm i](results/segmentation/02FVA_i.png) |

### Vector phổ FFT của năm nguyên âm

Mỗi đường biểu diễn là vector mẫu trung bình của một nguyên âm, được tính từ 28 người nói trong tập huấn luyện. Hình dưới dùng N_FFT = 512 và gồm cả vùng tần số thấp phóng to lẫn toàn dải.

![Vector mẫu FFT cho năm nguyên âm](results/bt1_fft/templates_NFFT512.png)

### Độ chính xác theo kích thước FFT

| N_FFT | Số chiều phổ một phía | Độ chính xác kiểm thử |
|---:|---:|---:|
| 512 | 257 | 90.00% (63/70) |
| 1024 | 513 | 90.00% (63/70) |
| 2048 | 1025 | 90.00% (63/70) |

![Ma trận nhầm lẫn tốt nhất, N_FFT = 512](results/bt1_fft/confusion_best.png)

Ma trận nhầm lẫn cho thấy /a/, /e/, /o/, /u/ được nhận đúng 13/14 mẫu mỗi loại; /i/ được nhận đúng 11/14 mẫu. Lỗi thường gặp nhất là /i/ bị dự đoán thành /u/ (3 mẫu).

## Phương pháp

```text
Tệp WAV
  -> chuẩn hóa biên độ
  -> chia khung 25 ms, dịch khung 10 ms
  -> tính năng lượng ngắn hạn (STE), dùng ngưỡng Otsu xác định tiếng nói
  -> gộp khoảng lặng ngắn và chọn đoạn nguyên âm dài nhất
  -> lấy 1/3 ở giữa làm vùng ổn định
  -> cửa sổ Hamming, tính phổ biên độ FFT (N_FFT = 512 / 1024 / 2048)
  -> chuẩn hóa vector phổ theo chuẩn L2
  -> trung bình các khung thành vector cho mỗi tệp
  -> trung bình vector theo nguyên âm trên 28 người nói để tạo 5 mẫu
  -> phân loại bằng khoảng cách Euclidean nhỏ nhất
```

### Tham số và lựa chọn

| Thành phần | Cấu hình | Mục đích |
|---|---|---|
| Khung tín hiệu | 400 mẫu (25 ms), bước 10 ms | Phân tích phổ ngắn hạn |
| Cửa sổ | Hamming | Giảm rò rỉ phổ ở biên khung |
| Vùng đặc trưng | 1/3 giữa của đoạn nguyên âm | Hạn chế ảnh hưởng của chuyển tiếp đầu và cuối |
| FFT | N_FFT = 512, 1024, 2048 | So sánh độ phân giải và số chiều phổ |
| Chuẩn hóa | Chuẩn L2 | Giảm ảnh hưởng của cường độ ghi âm |
| Phân loại | Khoảng cách Euclidean tới 5 vector mẫu | Chọn nguyên âm có mẫu gần nhất |

## Kết quả đánh giá

Tập dữ liệu gồm 140 tệp huấn luyện từ 28 người nói và 70 tệp kiểm thử từ 14 người nói, với năm nguyên âm mỗi người. Các kết quả kiểm thử được báo cáo theo từng nguyên âm:

| N_FFT | Số chiều | /a/ | /e/ | /i/ | /o/ | /u/ | Tổng |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 257 | 92.9% | 92.9% | 78.6% | 92.9% | 92.9% | **90.0%** |
| 1024 | 513 | 92.9% | 92.9% | 78.6% | 92.9% | 92.9% | **90.0%** |
| 2048 | 1025 | 92.9% | 92.9% | 78.6% | 92.9% | 92.9% | **90.0%** |

Thử nghiệm đối chiếu dùng kiểm định chéo 4 phần trên tập huấn luyện để chọn cấu hình. Chuẩn hóa L2 đạt 87.86% CV, so với 82.14% khi không chuẩn hóa ở N_FFT = 512. Khi độ dài khung tăng bằng N_FFT, kết quả kiểm thử giảm còn 85.71%, 78.57% và 77.14% lần lượt với N_FFT = 512, 1024 và 2048.

**Nhận xét:** tăng N_FFT không cải thiện kết quả trên tập dữ liệu này. Nhầm lẫn chủ yếu nằm ở nguyên âm /i/. Phổ FFT thô có thể giữ các đặc điểm hài âm gắn với cao độ từng người nói, làm một số mẫu /i/ gần mẫu /u/ hơn. Đây là hướng có thể tiếp tục khảo sát bằng các đặc trưng phổ như MFCC ở bài tiếp theo.

## Cấu trúc dự án

```text
.
├── README.md
├── requirements.txt
├── data/
│   └── Dataset_vowels/
│       ├── NguyenAmHuanLuyen-16k/
│       └── NguyenAmKiemThu-16k/
├── src/
│   ├── common.py       # cấu hình dữ liệu, phân đoạn, hàm vẽ và tiện ích
│   ├── features.py     # trích xuất vector phổ FFT
│   └── bt1_fft.py      # chạy đánh giá BT1 và xuất kết quả
└── results/
    ├── segmentation/  # ảnh minh họa các ví dụ phân đoạn
    └── bt1_fft/       # ảnh, CSV dự đoán và tổng kết
```

Nhánh hiện có dữ liệu nguyên âm trong `data/Dataset_vowels/`. Nếu tải mã nguồn không kèm dữ liệu, cần đặt bộ dữ liệu vào đúng cấu trúc trên trước khi chạy. Các thư viện cần thiết được liệt kê trong `requirements.txt`.

## Cài đặt và chạy

Yêu cầu Python 3.10 trở lên.

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux: dùng lệnh activate tương ứng của shell
pip install -r requirements.txt
python src/bt1_fft.py
```

Sau khi chạy, chương trình ghi các tệp dự đoán, biểu đồ vector mẫu, ma trận nhầm lẫn và bảng tổng kết vào `results/bt1_fft/`; hình phân đoạn mẫu nằm trong `results/segmentation/`.

## Tệp kết quả

| Tệp | Nội dung |
|---|---|
| `results/bt1_fft/predictions_NFFT512.csv` | Nhãn thật, nhãn dự đoán, kết quả đúng/sai và khoảng cách tới từng mẫu với N_FFT = 512 |
| `results/bt1_fft/predictions_NFFT1024.csv` | Dự đoán với N_FFT = 1024 |
| `results/bt1_fft/predictions_NFFT2048.csv` | Dự đoán với N_FFT = 2048 |
| `results/bt1_fft/accuracy_by_NFFT.csv` | Độ chính xác tổng và theo từng nguyên âm |
| `results/bt1_fft/ablation.csv` | Kết quả đối chiếu chuẩn hóa và độ dài khung |
| `results/bt1_fft/summary.md` | Bảng tổng kết và ma trận nhầm lẫn dạng Markdown |
| `results/bt1_fft/templates_NFFT*.png` | Đồ thị vector mẫu theo từng N_FFT |
| `results/bt1_fft/confusion_best.png` | Ma trận nhầm lẫn cho cấu hình đại diện |

## Tài liệu tham khảo

1. Đề thi cuối kỳ học phần Xử lý tín hiệu số K23KTMT - Bài 1.
2. Ninh Khánh Duy, *Chapter 6 - Speech Signal Processing*, Lecture 6.1-6.3.
3. K. Prahallad, *Spectrogram, Cepstrum and Mel-Frequency Analysis*, CMU.
4. Ninh Khánh Duy, Nguyễn Bình Thiên, “So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh”, CITA 2021.
5. *Hands-on Lab on Speech Processing - Time-domain / Frequency-domain Processing*, 2021.
6. *Short-Term Frequency Domain Processing of Speech*, IIT Guwahati Virtual Lab.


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

