# Bài 4 — Nhận dạng 52 từ rời rạc bằng MFCC và GMM-HMM

## Thông tin nhóm 4

- **Học phần** · Xử lí tiếng nói
- **Giảng viên** · TS. Ninh Khánh Duy
- **Đề tài** · Phân tích phổ và nhận dạng tiếng nói · Bài 4
- **Bài báo tham khảo** · Lê Vũ Công Hòa và cộng sự, *Xây dựng mô-đun điều khiển bằng giọng nói trong ứng dụng đọc báo điện tử cho người khiếm thị* (CITA 2017).

| Họ và tên | MSSV | GitHub ID | Bài phụ trách |
|---|---|---|---|
| Châu Văn Luận | 102230305 | [cluan091005](https://github.com/cluan091005) | Bài 1 |
| Nguyễn Đức Khôi Nguyên | 102230309 | [khoinguyen2108-oos](https://github.com/khoinguyen2108-oos) | Bài 3 và 4 |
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
