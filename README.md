# BT1 - Nhận dạng nguyên âm tiếng Việt bằng đặc trưng phổ FFT
# XEM CHI TIẾT CÁC HÌNH, SOURCE CODE CÁC NHÁNH BT1, 2, 3, 4

## Thông tin nhóm 4

- **Học phần** · Xử lí tiếng nói
- **Giảng viên** · TS. Ninh Khánh Duy
- **Đề tài** · Phân tích phổ và nhận dạng tiếng nói · Bài 1
- **Bài báo tham khảo** · Ninh Khánh Duy và Nguyễn Bình Thiên, *So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh* (CITA 2021).

| Họ và tên | MSSV | GitHub ID | Bài phụ trách |
|---|---|---|---|
| Châu Văn Luận | 102230305 | [cluan091005](https://github.com/cluan091005) | Bài 1 |
| Nguyễn Đức Khôi Nguyên | 102230309 | [khoinguyen2108-oos](https://github.com/khoinguyen2108-oos) | Bài 3 và 4 |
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




# Bài 4 — Nhận dạng 52 từ rời rạc bằng MFCC và GMM-HMM

## Thông tin nhóm 4

- **Học phần** · Xử lí tiếng nói
- **Giảng viên** · TS. Ninh Khánh Duy
- **Đề tài** · Phân tích phổ và nhận dạng tiếng nói · Bài 4
- **Bài báo tham khảo** · Lê Vũ Công Hòa và cộng sự, *Xây dựng mô-đun điều khiển bằng giọng nói trong ứng dụng đọc báo điện tử cho người khiếm thị* (CITA 2017).

| Họ và tên | MSSV | GitHub ID | Bài phụ trách |
|---|---|---|---|
| Châu Văn Luận | 102230305 | [cluan091005](https://github.com/cluan091005) | Bài 1 |
| Nguyễn Đức Khôi Nguyên | 102230309 | [khoinguyen2108-oos](https://github.com/khoinguyen2108-oos) | Bài 3 |
| Nguyễn Thị Như Quỳnh | 102240429 | [Wendynguyen2002](https://github.com/Wendynguyen2002) | Bài 2 và 4 |

Mỗi từ được mô hình hoá bằng một HMM trái-phải. Đầu vào là chuỗi MFCC 39 chiều, mỗi trạng thái dùng phân phối Gaussian hỗn hợp với hiệp phương sai đường chéo.

## Dữ liệu và cấu trúc

Tập train gồm 20 người nói A..T, mỗi người 52 từ, tổng 1.040 file. Mã số trong tên file được ánh xạ sang từ bằng `Dataset_words/TextLabels.txt`; ví dụ `A01.wav` tương ứng `VC001`.

```text
.
├── README.md
├── requirements.txt
├── xulytrain.py
├── chaytest.py
├── Dataset_words/
│   ├── TextLabels.txt
│   ├── TextLabels.docx
│   ├── train/<nguoi_noi>/<nguoi_noi><so_thu_tu>.wav
│   └── test/                      ← đặt file test GV gửi vào đây
└── results_bt4/
    ├── models.npz
    ├── manifest.json
    ├── split.json
    ├── hmm_grid.csv
    ├── training_diagnostics.csv
    ├── segmentation_frames.csv
    ├── predictions_cv.csv
    ├── predictions_train.csv
    ├── vocab_nstates.csv
    ├── summary.txt
    ├── figures/
    │   ├── confusion_cv.png / confusion_cv.csv
    │   └── presentation/
    └── test/                      ← chaytest.py ghi kết quả test vào đây
```

Bộ kết quả hiện tại chưa có tập test chính thức. Khi GV gửi dữ liệu, chép file vào `Dataset_words/test/`. Có thể để file phẳng (`U01.wav` … `U52.wav`) hoặc chia thư mục theo người nói như train.

## Cài đặt

Chạy lệnh tại thư mục gốc của nhánh sau khi tải mã nguồn:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Trên Linux/macOS, kích hoạt bằng `source .venv/bin/activate`. Có thể gọi trực tiếp Python trong môi trường ảo nếu không kích hoạt được.

## Huấn luyện và lựa chọn mô hình

Chương trình không ghi đè thư mục đã có `manifest.json`. Để giữ nguyên kết quả có sẵn, chạy với thư mục đầu ra mới:

```bash
python xulytrain.py --out results_bt4_new
```

Pipeline:

1. Đọc WAV, chuyển mono 16 kHz, bỏ DC, chuẩn hoá biên độ đỉnh.
2. Phân đoạn từ bằng năng lượng ngắn hạn: log-STE trên khung 25 ms, bước 10 ms. Ngưỡng Otsu tính trên histogram 100 bin của từng file. Gộp các khoảng lặng nội bộ ngắn hơn 300 ms, bỏ đoạn tiếng nói ngắn hơn 60 ms, rồi lấy từ đoạn tiếng nói đầu tiên đến đoạn cuối cùng, nới thêm 50 ms mỗi bên.
3. Trích MFCC theo các bước: pre-emphasis α = 0,97 → khung 25 ms, bước 10 ms → cửa sổ Hamming → FFT 512 → 40 bộ lọc Mel → log → DCT. Đặc trưng gồm 12 hệ số cepstrum c1..c12 và log năng lượng E, thêm Δ và ΔΔ, tổng 39 chiều. Toàn bộ chuỗi khung được giữ nguyên, không lấy trung bình.
4. Chia **4-fold cross-validation theo người nói** (seed 2026), mỗi fold 5 người. Mỗi lượt huấn luyện trên 15 người (780 file) và đánh giá trên 5 người còn lại (260 file). Mỗi người nói nằm ở fold kiểm tra đúng một lần.

   | Fold | Người nói kiểm tra |
   |---:|---|
   | 1 | C, N, O, R, T |
   | 2 | B, H, M, Q, S |
   | 3 | A, D, E, G, L |
   | 4 | F, I, J, K, P |

5. Khảo sát đủ 9 cặp s ∈ {1, 2, 3}, nMixes ∈ {1, 2, 3}. Số trạng thái mỗi từ được tính bằng `max(3, s × số âm vị)`. Số âm vị đếm từ chữ viết tiếng Việt: âm đầu + âm chính + âm cuối, trong đó nguyên âm đôi tính là 1. Xem số âm vị và số trạng thái của từng từ trong `vocab_nstates.csv`.
6. Huấn luyện mỗi HMM qua ba bước:
   - khởi tạo flat-start: chia đều mỗi chuỗi theo thời gian, chạy K-means trong từng trạng thái;
   - khởi tạo Viterbi: giải mã tìm chuỗi trạng thái tối ưu, ước tính lại Gaussian và xác suất chuyển, lặp đến khi phép gán không đổi;
   - tái ước tính bằng Baum–Welch (EM) đến khi log-likelihood tăng dưới 0,001 hoặc đủ 60 vòng.
7. Chọn cặp có accuracy CV trung bình cao nhất; nếu hoà thì ưu tiên mô hình ít tham số hơn. Sau đó huấn luyện lại trên toàn bộ 1.040 file và lưu 52 HMM.
8. Khi nhận dạng, tính log-likelihood bằng Forward trên 52 HMM và chọn nhãn có điểm lớn nhất. Viterbi dùng để tìm chuỗi trạng thái tối ưu của mô hình dự đoán.

Các tuỳ chọn khác:

```bash
python xulytrain.py --survey --out results_bt4_survey
python xulytrain.py --smoke --out results_bt4_smoke
```

`--survey` khảo sát thêm các cấu hình đặc trưng bằng CV với HMM tham chiếu s = 2, nMixes = 1, ví dụ khung/bước, pre-emphasis, FFT, số bộ lọc Mel, c0 thay cho log E, z-score. Mỗi cấu hình chỉ đổi một tham số so với cấu hình gốc. `--smoke` chạy thử một cấu hình với 3 vòng EM, không dùng làm kết quả chính thức.

## Kết quả hiện có

Cấu hình đặc trưng: `BASE`. Khung 25 ms, bước 10 ms, pre-emphasis 0,97, cửa sổ Hamming, FFT 512, 40 bộ lọc Mel, phổ công suất, 12 MFCC + log E + Δ + ΔΔ = 39 chiều, không chuẩn hoá z-score.

Accuracy CV 4-fold theo người nói (%) theo cấu hình HMM:

| nMixes | s = 1 | s = 2 | s = 3 |
|---:|---:|---:|---:|
| 1 | 73,56 | 77,79 | **80,87** |
| 2 | 76,63 | 79,42 | 80,48 |
| 3 | 80,19 | 79,13 | 79,62 |

**Cấu hình được chọn:** s = 3, nMixes = 1. Mô hình có 32.891 tham số, trong đó 38 từ dùng 9 trạng thái, 8 từ dùng 6, 5 từ dùng 3 và "Thổ địa" dùng 12.

| Chỉ số | Giá trị |
|---|---|
| CV 4-fold (trung bình ± độ lệch chuẩn) | **80,87% ± 8,35** (841/1.040 file đúng) |
| Từng fold | 78,08 / 83,08 / 92,69 / 69,62 |
| Train sau khi huấn luyện lại | 93,65% (974/1.040) |
| Hội tụ EM khi huấn luyện lại | 41/52 HMM hội tụ; 11 HMM dừng ở 60 vòng |

Đây là đánh giá CV trên những người nói không có trong lượt huấn luyện, chưa phải accuracy test độc lập.

**Phân tích lỗi CV**, tính từ `predictions_cv.csv` và `confusion_cv.csv`:

- **Theo người nói:** 9/20 người đạt ≥ 92%. Thấp nhất là I (9,6%), R (55,8%), N (63,5%), J (69,2%). Fold 4 thấp nhất (69,62%) vì chứa người nói I.
- **Theo từ:** khó nhất là các nguyên âm đơn O (50%), A (55%), I (60%), tiếp theo là Giảm, Tới (65%). Đây là những từ ngắn, chỉ có 1–3 âm vị.
- **Cặp nhầm nhiều nhất:**

| Đúng → Dự đoán | Số lần |
|---|---:|
| O → To | 8 |
| I → Chín | 4 |
| Tươi → Lui | 4 |
| Tới → Tươi | 4 |
| Lại → Bài | 4 |
| A → Tám | 3 |

Phần lớn các cặp nhầm có cùng nguyên âm chính và chỉ khác phụ âm đầu hoặc âm cuối, ví dụ O/To, A/Tám, Lại/Bài.

![Ma trận nhầm lẫn CV](results_bt4/figures/confusion_cv.png)

![Chọn mô hình HMM bằng CV](results_bt4/figures/presentation/C06b_hmm_heatmap.png)

![Accuracy CV theo người nói](results_bt4/figures/presentation/C07_validation_by_speaker.png)

![Hội tụ EM của 52 từ](results_bt4/figures/presentation/C03_EM_52words.png)

## Kiểm thử

Dùng mô hình đã có trong `results_bt4/` khi nhận tập test chính thức:

```bash
python chaytest.py
```

Lệnh trên mặc định đọc `Dataset_words/test/` và ghi kết quả vào `results_bt4/test/`. Có thể chỉ định thư mục khác:

```bash
python chaytest.py --test <thu_muc_test>
python chaytest.py --test <thu_muc_test> --labels-csv dapan.csv
python chaytest.py --test Dataset_words/test --out results_bt4_new
```

Nhãn đúng của file test được lấy theo thứ tự:

1. `--labels-csv`, mỗi dòng `tên_file,mã_hoặc_từ`, ví dụ `U35.wav,VC035` hoặc `U35.wav,Không`;
2. tên file theo quy ước train: 1–2 chữ cái người nói + số thứ tự 1..52, ví dụ `U35.wav`, `U_35.wav`;
3. nếu không đọc được nhãn, file vẫn được nhận dạng nhưng không tính vào accuracy và ma trận nhầm lẫn.

Code kiểm tra checksum mô hình và kích thước tham số. Nếu mã người nói trùng train hoặc file WAV giống hệt train, code chỉ cảnh báo, không dừng. File lỗi được ghi lại và bỏ qua. Số hình Viterbi là 5 mẫu ngẫu nhiên; nếu có ít hơn 5 file thì vẽ tất cả.

Có thể chạy demo bằng dữ liệu train để kiểm tra pipeline:

```bash
python chaytest.py --test Dataset_words/train/A --demo
```

Kết quả demo nằm trong `results_bt4/demo/`. Không dùng số này làm accuracy test chính thức, vì các file đó đã được dùng để huấn luyện.

## Các file đầu ra

| File/thư mục | Nội dung |
|---|---|
| [split.json](results_bt4/split.json) | Danh sách người nói của 4 fold |
| [hmm_grid.csv](results_bt4/hmm_grid.csv) | Accuracy CV của 9 cấu hình HMM, từng fold và số tham số |
| [vocab_nstates.csv](results_bt4/vocab_nstates.csv) | Số âm vị và số trạng thái từng từ |
| [segmentation_frames.csv](results_bt4/segmentation_frames.csv) | Biên đoạn từ và số khung của từng file |
| [training_diagnostics.csv](results_bt4/training_diagnostics.csv) | Chẩn đoán huấn luyện: số vòng EM, trạng thái hội tụ, log-likelihood |
| [predictions_cv.csv](results_bt4/predictions_cv.csv) | Dự đoán out-of-fold của cấu hình được chọn |
| [predictions_train.csv](results_bt4/predictions_train.csv) | Dự đoán train sau khi huấn luyện lại |
| [models.npz](results_bt4/models.npz), [manifest.json](results_bt4/manifest.json) | 52 HMM, cấu hình và thông tin kiểm chứng |
| [summary.txt](results_bt4/summary.txt) | Tổng kết CV và train |
| `figures/confusion_cv.*` | Ma trận nhầm lẫn CV 52 × 52 |
| `figures/presentation/` | Tiền xử lý, MFCC, GMM, EM, ma trận chuyển trạng thái, heatmap chọn mô hình, accuracy theo người nói |
| `test/` hoặc `demo/` dưới thư mục kết quả | `predictions.csv`, confusion matrix, accuracy theo người nói/theo từ, 5 hình Viterbi, `viterbi_paths.csv`, `summary.txt` |

Trong confusion matrix, hàng là nhãn đúng, cột là nhãn dự đoán. Các số liệu trên lấy từ kết quả đã lưu trong `results_bt4/`.
