# BT1 - Nhận dạng nguyên âm tiếng Việt bằng đặc trưng phổ FFT

<p align="center">
  <strong>Bài tập lớn môn Xử lý tín hiệu số</strong><br>
  Nhận dạng 5 nguyên âm tiếng Việt /a/, /e/, /i/, /o/, /u/ với đặc trưng phổ FFT và so khớp mẫu
</p>

## Thông tin đề tài

| | |
|---|---|
| **Học phần** | Xử lý tín hiệu số |
| **Lớp học phần** | K23KTMT - `<Mã lớp học phần>` |
| **Giảng viên** | TS. Ninh Khánh Duy |
| **Đề tài** | Phân tích phổ và nhận dạng tiếng nói - Bài 1: Nhận dạng nguyên âm dùng đặc trưng phổ FFT |
| **Người thực hiện BT1** | Luan (`<Họ tên đầy đủ>` - `<MSSV>` - `<GitHub ID>`) |
| **Nhóm** | Nhóm 4 - `<Thông tin các thành viên>` |

> Trước khi nộp, cập nhật các trường thông tin cá nhân và mã lớp còn đặt trong dấu `<...>`.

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
