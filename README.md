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

Mỗi từ được mô hình hoá bằng một HMM trái-phải, sử dụng chuỗi MFCC 39 chiều và phân phối Gaussian hỗn hợp cho từng trạng thái.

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
│   └── train/<nguoi_noi>/<nguoi_noi><so_thu_tu>.wav
└── results_bt4/
    ├── models.npz
    ├── manifest.json
    ├── split.json
    ├── feature_survey.csv
    ├── hmm_grid.csv
    ├── training_diagnostics.csv
    ├── predictions_validation.csv
    ├── predictions_train.csv
    ├── vocab_nstates.csv
    ├── summary.txt
    ├── figures/
    └── demo/
```

Chưa có tập test chính thức trong phiên bản kết quả hiện tại. Khi có dữ liệu mới, đặt tại `Dataset_words/test/` theo cấu trúc tương tự train.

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

1. Đọc WAV, tiền xử lý và phân đoạn từ/khoảng lặng.
2. Trích xuất 13 MFCC + delta + delta-delta = 39 chiều.
3. Tách validation theo người nói: 15 người (780 file) để train, 5 người (260 file) để validation. Seed 2026; nhóm validation hiện có là A, D, H, M, N.
4. Khảo sát cấu hình đặc trưng bằng HMM tham chiếu s = 2, nMixes = 1, chọn theo validation.
5. Giữ cấu hình đặc trưng đã chọn và khảo sát đủ 9 cặp s ∈ {1, 2, 3}, nMixes ∈ {1, 2, 3}. Số trạng thái mỗi từ: `max(3, s × số âm vị ước lượng)`; số âm vị được ước lượng từ chữ viết trong code.
6. Chọn cấu hình có accuracy validation cao nhất, ưu tiên ít tham số khi hoà; huấn luyện lại trên toàn bộ 1.040 file và lưu 52 HMM.
7. Khi nhận dạng, tính log-likelihood bằng Forward trên 52 HMM và chọn nhãn có điểm lớn nhất. Viterbi dùng để tìm chuỗi trạng thái tối ưu của mô hình dự đoán.

Huấn luyện EM tối đa 60 vòng ở chế độ đầy đủ. Các tuỳ chọn khác:

```bash
python xulytrain.py --grid-only --out results_bt4_grid
python xulytrain.py --smoke --out results_bt4_smoke
```

`--grid-only` dùng đặc trưng BASE và chỉ khảo sát 9 HMM; `--smoke` chạy thử một cấu hình với 3 vòng EM, không dùng làm kết quả chính thức.

## Kết quả hiện có

Cấu hình đặc trưng chọn từ validation: `B_window_boxcar`, khung 25 ms, bước 10 ms, cửa sổ chữ nhật, FFT 512, 40 bộ lọc Mel, phổ công suất, MFCC 39 chiều, không pre-emphasis, không chuẩn hoá z-score.

Accuracy validation (%) theo cấu hình HMM:

| nMixes | s = 1 | s = 2 | s = 3 |
|---:|---:|---:|---:|
| 1 | 84,23 | 89,62 | 91,54 |
| 2 | 87,31 | 88,85 | 91,15 |
| 3 | 90,38 | **93,46** | 91,92 |

**Cấu hình được chọn:** s = 2, nMixes = 3. Accuracy validation: **93,46%**. Accuracy trên chính tập train sau huấn luyện lại: **99,42%**. Đây là đánh giá bằng một tập validation theo người nói, không phải CV 4-fold và chưa phải accuracy test độc lập.

![Ma trận nhầm lẫn validation](results_bt4/figures/confusion_validation.png)

![Hội tụ EM của 52 từ](results_bt4/figures/presentation/C03_EM_52words.png)

## Kiểm thử

Dùng mô hình đã có trong `results_bt4/` khi nhận tập test chính thức:

```bash
python chaytest.py --test Dataset_words/test
```

Nếu muốn dùng mô hình vừa huấn luyện vào thư mục mới:

```bash
python chaytest.py --test Dataset_words/test --out results_bt4_new
```

Code kiểm tra mã người nói trùng train, file WAV giống hệt train, checksum mô hình và kích thước tham số. Cần ít nhất 5 file để xuất Viterbi.

Có thể chạy demo bằng dữ liệu train để kiểm tra pipeline:

```bash
python chaytest.py --test Dataset_words/train/A --demo
```

Kết quả demo lưu sẵn là **100% (52/52)** trên dữ liệu có sẵn; không dùng số này làm accuracy test chính thức hoặc bằng chứng nhận dạng người nói mới.

## Các file đầu ra

| File/thư mục | Nội dung |
|---|---|
| [split.json](results_bt4/split.json) | Danh sách người nói train/validation |
| [feature_survey.csv](results_bt4/feature_survey.csv) | Khảo sát cấu hình tiền xử lý và MFCC |
| [hmm_grid.csv](results_bt4/hmm_grid.csv) | Kết quả 9 cấu hình HMM |
| [vocab_nstates.csv](results_bt4/vocab_nstates.csv) | Số âm vị ước lượng và số trạng thái từng từ |
| [training_diagnostics.csv](results_bt4/training_diagnostics.csv) | Chẩn đoán huấn luyện |
| [predictions_validation.csv](results_bt4/predictions_validation.csv) | Dự đoán trên tập validation |
| [predictions_train.csv](results_bt4/predictions_train.csv) | Dự đoán train sau khi huấn luyện lại |
| [models.npz](results_bt4/models.npz), [manifest.json](results_bt4/manifest.json) | 52 HMM, cấu hình và thông tin kiểm chứng |
| [summary.txt](results_bt4/summary.txt) | Tổng kết validation và train |
| `figures/presentation/` | Tiền xử lý, MFCC, GMM, EM, ma trận chuyển trạng thái và khảo sát tham số |
| `test/` hoặc `demo/` dưới thư mục kết quả | Dự đoán từng file, confusion matrix, accuracy theo lớp/người nói, 5 hình Viterbi và `viterbi_paths.csv` |

Trong confusion matrix, hàng là nhãn đúng, cột là nhãn dự đoán. Các số liệu trên được đối chiếu từ kết quả đã lưu trên nhánh, không phải lần chạy huấn luyện mới khi viết README.
