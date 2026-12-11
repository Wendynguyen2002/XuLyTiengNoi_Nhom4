# Bài 2 — Nhận dạng nguyên âm dùng MFCC và K-means

## Thông tin nhóm 4

- **Học phần** · Xử lí tiếng nói
- **Giảng viên** · TS. Ninh Khánh Duy
- **Đề tài** · Phân tích phổ và nhận dạng tiếng nói · Bài 2
- **Bài báo tham khảo** · Ninh Khánh Duy và Nguyễn Bình Thiên, *So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh* (CITA 2021).

| Họ và tên | MSSV | GitHub ID | Bài phụ trách |
|---|---|---|---|
| Châu Văn Luận | 102230305 | [cluan091005](https://github.com/cluan091005) | Bài 1 |
| Nguyễn Đức Khôi Nguyên | 102230309 | [khoinguyen2108-oos](https://github.com/khoinguyen2108-oos) | Bài 3 |
| Nguyễn Thị Như Quỳnh | 102240429 | [Wendynguyen2002](https://github.com/Wendynguyen2002) | Bài 2 và 4 |

Chương trình nhận dạng 5 nguyên âm `/a/`, `/e/`, `/i/`, `/o/`, `/u/` không phụ thuộc người nói, dùng MFCC 13 chiều và so khớp Euclidean với vector mẫu trung bình hoặc các tâm K-means.

## Dữ liệu và cấu trúc

- Train: 28 người × 5 nguyên âm = 140 file.
- Test: 14 người × 5 nguyên âm = 70 file, không trùng người nói với train.
- Nhãn được lấy từ tên file `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`.

```text
.
├── README.md
├── xulytrain.py
├── chaytest.py
├── Dataset_vowels/
│   ├── NguyenAmHuanLuyen-16k/<nguoi_noi>/{a,e,i,o,u}.wav
│   └── NguyenAmKiemThu-16k/<nguoi_noi>/{a,e,i,o,u}.wav
└── results_bt2/
    ├── models.npz
    ├── manifest.json
    ├── train_accuracy.csv
    ├── accuracy_by_K.csv
    ├── comparison_train_test.csv
    ├── predictions.csv
    ├── confusion_matrix.csv
    ├── summary.txt
    └── figures/B_frame20_hop10/presentation/
```

## Cài đặt và chạy

Nhánh hiện không có `requirements.txt`. Tạo môi trường ảo rồi cài các thư viện mà mã nguồn sử dụng:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy scipy soundfile librosa scikit-learn matplotlib
python xulytrain.py
python chaytest.py
```

Trên Linux/macOS, kích hoạt bằng `source .venv/bin/activate`. Huấn luyện và kiểm thử là hai bước riêng: `xulytrain.py` chỉ đọc train, lưu mẫu và cấu hình; `chaytest.py` dùng đúng mẫu đã lưu, không fit trên test.

Chọn file test dùng để minh hoạ các bước A, B, D:

```bash
python chaytest.py --example 32MTP/a.wav
```

Đổi đường dẫn dữ liệu hoặc đầu ra:

```bash
python xulytrain.py --train Dataset_vowels/NguyenAmHuanLuyen-16k --out results_bt2_new
python chaytest.py --test Dataset_vowels/NguyenAmKiemThu-16k --out results_bt2_new
```

## Phương pháp

1. Đọc WAV, chuyển mono/resample 16 kHz nếu cần, loại DC và chuẩn hoá biên độ.
2. Phân đoạn bằng STE và ngưỡng Otsu; lấy 1/3 giữa đoạn nguyên âm làm vùng ổn định.
3. Trích xuất 13 MFCC từ các khung ổn định.
4. Phương pháp cơ bản K = 1: trung bình các khung theo file, sau đó trung bình theo người nói để tạo 5 vector mẫu.
5. K-means K = 2, 3, 4, 5: phân cụm các khung thuộc cùng nguyên âm để tạo 5 × K tâm cụm.
6. Trung bình MFCC của file test, tính khoảng cách Euclidean đủ 13 chiều tới các mẫu và lấy nhãn của mẫu gần nhất.

Các hình 2D chỉ dùng minh hoạ; quyết định nhận dạng sử dụng đủ 13 chiều.

## Khảo sát và kết quả hiện có

`xulytrain.py` khảo sát độ dài khung/bước dịch, pre-emphasis, cửa sổ, FFT, số bộ lọc Mel và phổ biên độ/công suất. Cấu hình được chọn bằng accuracy trên chính tập train, ưu tiên phương pháp Mean rồi trung bình K = 2..5 khi hoà; **không thực hiện CV trong phiên bản này**.

Theo `manifest.json`, cấu hình được chọn là `B_frame20_hop10`: khung 20 ms, bước 10 ms, Hamming, FFT 512, 40 bộ lọc Mel, phổ công suất, không pre-emphasis. Khung 25 ms là cấu hình BASE đối chứng.

| K | Số file test đúng | Tổng file | Accuracy test (%) |
|---:|---:|---:|---:|
| 1 — Mean | 62 | 70 | 88,57 |
| 2 | 65 | 70 | 92,86 |
| 3 | 64 | 70 | 91,43 |
| 4 | 66 | 70 | 94,29 |
| 5 | 66 | 70 | 94,29 |

K = 4 và K = 5 cùng đạt cao nhất trong K = 2..5; chương trình dùng K = 4 để xuất chi tiết vì đây là K nhỏ nhất đồng hạng. Đây là K chọn để báo cáo theo test, không phải kết quả lựa chọn bằng validation. Điểm các cấu hình khác trên test chỉ được ghi để khảo sát, không dùng chọn cấu hình tiền xử lý.

## Đầu ra

| File | Nội dung |
|---|---|
| [models.npz](results_bt2/models.npz), [manifest.json](results_bt2/manifest.json) | Mẫu đã huấn luyện và cấu hình trích xuất |
| [train_accuracy.csv](results_bt2/train_accuracy.csv) | Khảo sát cấu hình trên train |
| [accuracy_by_K.csv](results_bt2/accuracy_by_K.csv) | So sánh K = 1..5 với MFCC 13 chiều |
| [comparison_train_test.csv](results_bt2/comparison_train_test.csv) | Đối chiếu accuracy train và test |
| [predictions.csv](results_bt2/predictions.csv) | Dự đoán từng file của K = 4; `correct`: 1 đúng, 0 sai |
| [confusion_matrix.csv](results_bt2/confusion_matrix.csv) | Hàng là nhãn đúng, cột là nhãn dự đoán |
| [summary.txt](results_bt2/summary.txt) | Tổng kết kết quả |

Hình minh hoạ A: tiền xử lý; B: MFCC; C: tạo mẫu/K-means và hội tụ SSE; D: so khớp và đánh giá. Confusion matrix đánh dấu tất cả trường hợp đồng hạng.

![Accuracy theo K](results_bt2/figures/B_frame20_hop10/presentation/D03_accuracy_by_K.png)

![Confusion matrix K = 4](results_bt2/figures/B_frame20_hop10/presentation/D04_confusion_K4.png)

Các số liệu trên lấy từ kết quả đã lưu trên nhánh, không phải lần chạy huấn luyện mới khi viết README.
