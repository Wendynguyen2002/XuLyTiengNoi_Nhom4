# Phân tích phổ và nhận dạng tiếng nói — Bài tập cuối kỳ

Dự án gồm 4 bài nhận dạng nguyên âm và từ rời rạc không phụ thuộc người nói, sử dụng đặc trưng FFT, MFCC, phân cụm K-means và mô hình Markov ẩn (HMM).

README mô tả toàn bộ dự án trong folder làm việc. Nhánh `BT3_KhoiNguyen` trên GitHub hiện chỉ chứa phần Bài 3 và các tài nguyên liên quan; để chạy cả 4 bài cần có đầy đủ mã nguồn và dữ liệu như cấu trúc bên dưới.

## 1. Tổng quan

| Bài | Nội dung | Đặc trưng | Phương pháp nhận dạng |
|---|---|---|---|
| 1 | Nhận dạng 5 nguyên âm | Phổ biên độ FFT | Khoảng cách Euclidean tới vector mẫu |
| 2 | Nhận dạng 5 nguyên âm | MFCC 13 chiều | Vector mẫu trung bình và K-means |
| 3 | Nhận dạng 5 nguyên âm | MFCC 13/26/39 chiều | Gaussian HMM và GMM-HMM |
| 4 | Nhận dạng 52 từ rời rạc | MFCC 39 chiều | GMM-HMM cho từng từ |

Các nhãn nguyên âm: `/a/`, `/e/`, `/i/`, `/o/`, `/u/`. Với tập nguyên âm, nhãn đúng được lấy từ tên file; với tập từ, nhãn được ánh xạ từ mã trong tên file sang `TextLabels.txt`.

## 2. Dữ liệu

| Tập dữ liệu | Số người nói | Số lớp | Số file |
|---|---:|---:|---:|
| Nguyên âm huấn luyện | 28 | 5 | 140 |
| Nguyên âm kiểm thử | 14 | 5 | 70 |
| Từ rời rạc huấn luyện | 20 | 52 | 1.040 |

- Dữ liệu nguyên âm có tần số lấy mẫu 16 kHz, mỗi file chứa một nguyên âm cùng khoảng lặng ở hai đầu.
- Các mã người nói trong tập train và test nguyên âm không trùng nhau.
- Dữ liệu từ gồm người nói `A` đến `T`, mỗi người có 52 file. Ví dụ `A01.wav` tương ứng mã `VC001` trong bảng nhãn.
- Folder hiện chưa có tập test độc lập cho Bài 4. Kết quả Bài 4 bên dưới được đánh giá bằng cross-validation theo người nói trên tập huấn luyện.

## 3. Cấu trúc thư mục

```text
.
├── README.md
├── requirements.txt
├── run_all.sh
├── data/
│   ├── Dataset_vowels/
│   │   ├── NguyenAmHuanLuyen-16k/<nguoi_noi>/{a,e,i,o,u}.wav
│   │   └── NguyenAmKiemThu-16k/<nguoi_noi>/{a,e,i,o,u}.wav
│   └── words/
│       ├── TextLabels.txt
│       ├── TextLabels.docx
│       └── train/<nguoi_noi>/<nguoi_noi><so_thu_tu>.wav
├── src/
│   ├── common.py             # Đọc WAV, phân đoạn, đánh giá, confusion matrix
│   ├── features.py           # Trích xuất FFT, MFCC, delta và delta-delta
│   ├── hmm_utils.py          # Khởi tạo, huấn luyện HMM, hội tụ EM và Viterbi
│   ├── bt1_fft.py
│   ├── bt2_mfcc_kmeans.py
│   ├── bt3_mfcc_hmm.py
│   ├── bt4_word_hmm.py
│   └── bt4_predict.py
├── models/
│   ├── bt3/best_models.pkl
│   └── bt4/best_models.pkl
└── results/
    ├── segmentation/
    ├── bt1_fft/
    ├── bt2_mfcc_kmeans/
    ├── bt3_mfcc_hmm/
    └── bt4_word_hmm/
```

## 4. Cài đặt và chạy

Chạy các lệnh tại thư mục gốc dự án. Các thư viện cần thiết được liệt kê trong [requirements.txt](requirements.txt).

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Nếu không kích hoạt môi trường ảo, có thể dùng trực tiếp `.\.venv\Scripts\python.exe` thay cho `python` ở các lệnh tiếp theo.

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Chạy từng bài

```bash
python src/bt1_fft.py
python src/bt2_mfcc_kmeans.py
python src/bt3_mfcc_hmm.py --jobs 2
python src/bt4_word_hmm.py --jobs 2
```

Bài 3 và Bài 4 hỗ trợ `--jobs` để giới hạn số tác vụ song song; mặc định `-1` sử dụng các CPU khả dụng. Có thể chạy thử với lưới nhỏ:

```bash
python src/bt3_mfcc_hmm.py --quick --jobs 2
python src/bt4_word_hmm.py --quick --jobs 2
```

`--quick` không chạy đầy đủ thí nghiệm và ghi kết quả vào cùng thư mục đầu ra. Để tạo kết quả đầy đủ dùng cho báo cáo, chạy lại không có `--quick`.

Khi có đủ cả 4 bài, có thể chạy tuần tự trong Bash hoặc Git Bash:

```bash
bash run_all.sh
```

## 5. Tiền xử lý và đặc trưng

1. Đọc file WAV, chuyển về mono nếu cần và resample về 16 kHz.
2. Loại bỏ thành phần DC và chuẩn hoá biên độ theo giá trị tuyệt đối lớn nhất của từng file.
3. Phân đoạn tiếng nói bằng năng lượng ngắn hạn (STE): khung 25 ms, bước dịch 10 ms, ngưỡng Otsu trên log-STE; gộp khoảng lặng bên trong ngắn hơn 300 ms và bỏ đoạn tiếng nói ngắn hơn 60 ms.
4. Bài 1–2 lấy 1/3 giữa của đoạn nguyên âm làm vùng ổn định. Bài 3 sử dụng toàn bộ đoạn nguyên âm. Bài 4 lấy từ đầu đoạn tiếng nói đầu tiên đến cuối đoạn cuối cùng và thêm biên 50 ms.
5. FFT và MFCC sử dụng cửa sổ Hamming. MFCC dùng FFT 512 điểm, 40 bộ lọc Mel và 13 hệ số tĩnh `c0…c12`; ghép thêm đặc trưng động để có 26 hoặc 39 chiều.

![Ví dụ phân đoạn nguyên âm](results/segmentation/01MDA_a.png)

## 6. Bài 1 — Nhận dạng nguyên âm dùng FFT

**Phương pháp:** tính phổ biên độ FFT của từng khung trong vùng ổn định và chuẩn hoá L2. Lấy trung bình các vector khung để tạo vector cho từng file, sau đó lấy trung bình theo người nói để tạo một vector mẫu cho mỗi nguyên âm. File test được gán nhãn của vector mẫu có khoảng cách Euclidean nhỏ nhất.

| N_FFT | Số chiều phổ một phía | Accuracy test (%) |
|---:|---:|---:|
| 512 | 257 | 90,00 |
| 1024 | 513 | 90,00 |
| 2048 | 1025 | 90,00 |

Khung phân tích cố định 400 mẫu; tăng N_FFT trong thí nghiệm này bổ sung zero-padding và không thay đổi accuracy quan sát được. Cấu hình dùng để minh hoạ confusion matrix là N_FFT = 512, đúng 63/70 file. Cặp nhầm nhiều nhất là `/i/ → /u/`, 3 lần.

**Đầu ra:** bảng accuracy theo N_FFT, dự đoán từng file, hình vector mẫu, confusion matrix và bảng thử nghiệm phụ về độ dài khung/chuẩn hoá.

Chi tiết: [Báo cáo Bài 1](results/bt1_fft/summary.md) và [bảng accuracy](results/bt1_fft/accuracy_by_NFFT.csv).

![Ma trận nhầm lẫn Bài 1](results/bt1_fft/confusion_best.png)

## 7. Bài 2 — Nhận dạng nguyên âm dùng MFCC và K-means

**Phương pháp cơ bản:** tính MFCC 13 chiều trong vùng ổn định, lấy trung bình theo file và theo người nói để tạo một vector mẫu cho mỗi nguyên âm.

**Phần K-means:** gom tất cả vector MFCC của các khung ổn định thuộc cùng nguyên âm để phân thành K cụm, với K thuộc {2, 3, 4, 5}. File test được biểu diễn bằng vector MFCC trung bình và so khớp Euclidean với 5 × K tâm cụm.

| Phương pháp | K | CV train (%) | Test, seed 0 (%) | Test, trung bình ± độ lệch chuẩn qua 5 seed (%) |
|---|---:|---:|---:|---:|
| Vector mẫu trung bình | 1 | 85,71 | 92,86 | 92,86 ± 0,00 |
| K-means | 2 | 87,14 | 92,86 | 92,86 ± 0,00 |
| K-means | 3 | 88,57 | 88,57 | 88,57 ± 0,00 |
| K-means | 4 | 84,29 | 94,29 | 94,86 ± 0,70 |
| K-means | 5 | 87,14 | 94,29 | 94,57 ± 0,57 |

Code hiện tại chọn K = 4 để xuất confusion matrix vì đây là K đầu tiên đạt accuracy test cao nhất ở seed 0, đúng 66/70 file. Đây là lựa chọn theo kết quả test; bảng CV được xuất để tham khảo. Nếu chọn K theo cột CV của các thí nghiệm hiện có thì K = 3 đạt cao nhất, 88,57%.

**Đầu ra:** bảng so sánh theo K, dự đoán từng file, hình vector mẫu/tâm cụm và confusion matrix của phương pháp cơ bản và K-means.

Chi tiết: [Báo cáo Bài 2](results/bt2_mfcc_kmeans/summary.md) và [bảng accuracy](results/bt2_mfcc_kmeans/accuracy_by_K.csv).

![Ma trận nhầm lẫn Bài 2, K = 4](results/bt2_mfcc_kmeans/confusion_best.png)

## 8. Bài 3 — Nhận dạng nguyên âm dùng MFCC và HMM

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

## 9. Bài 4 — Nhận dạng 52 từ rời rạc dùng MFCC và HMM

Mỗi từ được biểu diễn bởi một HMM trái-phải, sử dụng chuỗi MFCC 39 chiều. Số trạng thái của từng từ được tính theo công thức:

```text
nStates(từ) = max(3, s × số âm vị ước lượng của từ)
s ∈ {1, 2, 3}; nMixes ∈ {1, 2, 3}
```

Số âm vị được ước lượng bằng quy tắc xử lý chữ viết tiếng Việt trong `count_phonemes()`. Bảng số âm vị và số trạng thái từng từ được lưu tại `vocab_nstates.csv`.

Thực hiện 4-fold CV theo người nói trên 20 người train, mỗi fold giữ lại 5 người. Sau khi chọn cấu hình, huấn luyện lại trên toàn bộ 1.040 file.

| nMixes | s = 1, CV (%) | s = 2, CV (%) | s = 3, CV (%) |
|---:|---:|---:|---:|
| 1 | 75,29 | 78,17 | 80,67 |
| 2 | 79,42 | 81,73 | **83,17** |
| 3 | 79,33 | 80,29 | 79,33 |

**Cấu hình được chọn:** s = 3, nMixes = 2; accuracy CV **83,17% ± 10,33**. Accuracy trên chính tập train sau khi huấn luyện lại là 99,13%; số này không thay thế kết quả kiểm thử trên người nói mới.

Confusion matrix hiện có được tổng hợp từ dự đoán out-of-fold của 1.040 file train: mỗi file được nhận dạng bằng mô hình của fold không dùng người nói đó để huấn luyện. Hai cặp nhầm nhiều nhất là **Lặp → Đọc** và **Một → Mục**, mỗi cặp 4 lần.

**Đầu ra:** bảng CV từng fold, bảng trạng thái từng từ, dự đoán out-of-fold, accuracy từng từ, confusion matrix 52 × 52, hình hội tụ EM, ví dụ Viterbi theo fold và mô hình đã huấn luyện lại.

Chi tiết: [Báo cáo Bài 4](results/bt4_word_hmm/summary.md).

![Ma trận nhầm lẫn CV Bài 4](results/bt4_word_hmm/cv_best/confusion_cv.png)

### Kiểm thử khi có dữ liệu mới

Đặt dữ liệu vào `data/words/test/` theo cấu trúc tương tự train, giữ quy ước tên file để chương trình lấy nhãn đúng. Dùng mô hình đã lưu:

```bash
python src/bt4_predict.py --test data/words/test
```

Kết quả mặc định lưu tại `results/bt4_word_hmm/exam_test/`, gồm dự đoán từng file, confusion matrix, accuracy từng từ và Viterbi 5 mẫu khi có đủ dữ liệu.

Nhận dạng một file:

```bash
python src/bt4_predict.py --file data/words/train/A/A01.wav
```

Lệnh trên minh hoạ cách gọi; file thuộc train không dùng để đánh giá khả năng tổng quát hoá. Nếu muốn chọn mô hình, huấn luyện lại rồi kiểm thử trong cùng lần chạy:

```bash
python src/bt4_word_hmm.py --test data/words/test --jobs 2
```

## 10. Tổng hợp kết quả hiện có

| Bài | Cấu hình được báo cáo | Cách đánh giá | Accuracy (%) |
|---|---|---|---:|
| 1 | FFT 512, vector mẫu, Euclidean | Test: 70 file | 90,00 |
| 2 | MFCC 13, K-means K = 4, seed 0 | Test: 70 file; K chọn theo test | 94,29 |
| 3 | MFCC 26, HMM 3 trạng thái, 2 Gaussian | Test: 70 file; mô hình chọn bằng CV | 97,14 |
| 4 | MFCC 39, s = 3, 2 Gaussian | CV 4-fold theo người nói: 1.040 file | 83,17 |

Accuracy = số file dự đoán đúng / tổng số file đánh giá × 100%. Trong confusion matrix, hàng là nhãn đúng và cột là nhãn dự đoán. Kết quả CV và test được trình bày riêng vì sử dụng các quy trình đánh giá khác nhau.

Các số liệu trên được đối chiếu từ kết quả đã lưu trong `results/`, không phải một lần huấn luyện mới khi viết README. Phiên bản HMM hiện tại vẫn có cơ chế bỏ qua lỗi fit và fallback giảm nMixes; cần xử lý và chạy lại trước khi xác nhận khả năng tái lập đầy đủ bảng thí nghiệm. Hình confusion matrix hiện chỉ đánh dấu cặp nhầm đầu tiên khi có nhiều cặp đồng hạng.

## 11. Tài liệu tham khảo

1. Ninh Khánh Duy, Nguyễn Bình Thiên, *So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh*, CITA 2021.
2. Lê Vũ Công Hòa và cộng sự, *Xây dựng mô-đun điều khiển bằng giọng nói trong ứng dụng đọc báo điện tử cho người khiếm thị*, CITA 2017.
3. L. R. Rabiner, *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*, Proceedings of the IEEE, 1989.
4. [Mã nguồn HMM được ghi nhận trong phần cài đặt](https://github.com/tunghia1890/101_HMMSpeechRecognition).
