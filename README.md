# Phân tích phổ và nhận dạng tiếng nói — Bài thi cuối kỳ

| | |
|---|---|
| **Tên học phần** | Xử lý tín hiệu số |
| **Lớp học phần** | `<MÃ LỚP HP>` (K23KTMT) |
| **Giảng viên** | TS. Ninh Khánh Duy |
| **Tên đề tài** | Phân tích phổ và nhận dạng tiếng nói: nhận dạng nguyên âm và từ rời rạc không phụ thuộc người nói dùng đặc trưng FFT, MFCC, phân cụm K-means và mô hình Markov ẩn (HMM) |
| **Bài báo tham khảo chính** | [4] Ninh Khánh Duy, Nguyễn Bình Thiên, *So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh*, CITA 2021 · [3] Lê Vũ Công Hòa et al., *Xây dựng mô-đun điều khiển bằng giọng nói trong ứng dụng đọc báo điện tử cho người khiếm thị*, CITA 2017 |
| **Bài tập đã làm** | BT1, BT2 (gồm phần nâng cao K-means), BT3, BT4 |

### Thành viên nhóm `<TÊN NHÓM>`

| STT | Họ và tên | MSSV | GitHub ID | Phụ trách |
|---|---|---|---|---|
| 1 | Nguyễn Hữu Trọng | 102240426 | `@<github-id>` | `<BT…>` |
| 2 | `<Họ tên>` | `<MSSV>` | `@<github-id>` | `<BT…>` |
| 3 | `<Họ tên>` | `<MSSV>` | `@<github-id>` | `<BT…>` |

---

## 1. Cấu trúc repo

```
.
├── README.md
├── requirements.txt
├── run_all.sh                     # chạy BT1 -> BT4
├── github_link.txt                # link repo (nộp kèm)
├── data/
│   ├── Dataset_vowels/
│   │   ├── NguyenAmHuanLuyen-16k/ # train: 28 người x 5 nguyên âm = 140 file
│   │   └── NguyenAmKiemThu-16k/   # test : 14 người x 5 nguyên âm =  70 file
│   └── words/
│       ├── TextLabels.docx / TextLabels.txt   # mã VC001..VC052 -> từ
│       └── train/A..T/<Spk><NN>.wav           # 20 người x 52 từ = 1040 file
│       (test/ : GV cung cấp lúc thi, cùng cấu trúc)
├── src/
│   ├── common.py          # đọc wav, phân đoạn STE + Otsu, vùng ổn định, confusion matrix
│   ├── features.py        # FFT, MFCC (+delta, delta-delta)
│   ├── hmm_utils.py       # HMM trái-phải (GaussianHMM/GMMHMM), flat-start, Viterbi, vẽ hình
│   ├── bt1_fft.py
│   ├── bt2_mfcc_kmeans.py
│   ├── bt3_mfcc_hmm.py
│   ├── bt4_word_hmm.py    # chọn mô hình (CV) + re-train + (tuỳ chọn) test
│   └── bt4_predict.py     # kiểm thử BT4 tại buổi thi bằng mô hình đã lưu
├── models/                # mô hình HMM đã huấn luyện (pickle)
└── results/               # bảng, hình, CSV kết quả của từng BT
```

## 2. Cài đặt & chạy

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/bt1_fft.py             # ~5 s
python src/bt2_mfcc_kmeans.py     # ~10 s
python src/bt3_mfcc_hmm.py        # ~5-10 phút (27 cấu hình x 4 fold); --quick để thử nhanh
python src/bt4_word_hmm.py        # ~30-40 phút (9 cấu hình x 4 fold x 52 HMM)
```

**Buổi thi — kiểm thử BT4 với tập test GV cung cấp** (chép vào `data/words/test/`, cùng cấu trúc `<Spk>/<Spk><NN>.wav`):

```bash
python src/bt4_predict.py --test data/words/test              # dùng mô hình đã lưu, ~10 giây
python src/bt4_predict.py --file duong_dan/file.wav           # nhận dạng 1 file
```
Kết quả: `results/bt4_word_hmm/exam_test/` (dự đoán từng file, độ chính xác, ma trận nhầm lẫn 52x52, Viterbi 5 mẫu ngẫu nhiên).

Đã kiểm tra với Python 3.13, numpy 2.5, librosa 1.0, hmmlearn 0.3.3, scikit-learn 1.9.

## 3. Phương pháp chung

**Phân đoạn nguyên âm / khoảng lặng (thuật toán 1, Chapter 6):** khung 25 ms, dịch 10 ms → năng lượng ngắn hạn STE (dB) → ngưỡng tự động **Otsu** trên histogram log-STE của từng file (không cần nhãn) → gộp khoảng lặng < 300 ms, bỏ đoạn tiếng nói < 60 ms → nguyên âm = đoạn tiếng nói dài nhất (BT4: từ đầu đoạn đầu tiên tới cuối đoạn cuối cùng, nới 50 ms). Vùng ổn định = 1/3 giữa của nguyên âm.

![segmentation](results/segmentation/01MDA_a.png)

---

## 4. Kết quả

> Các số liệu dưới đây được sinh tự động bởi code (xem `results/*/summary.md`).

### BT1 — FFT (Euclidean, 1 vector/nguyên âm)

Khung 25 ms, Hamming, `numpy.fft.rfft` với N_FFT điểm, |X| chuẩn hoá L2 (bỏ ảnh hưởng độ to; chọn bằng CV trên train), số chiều = N_FFT/2+1 (phổ đối xứng).

| N_FFT | Số chiều | Độ chính xác test |
|---|---|---|
| 512 | 257 | **90.00%** |
| 1024 | 513 | 90.00% |
| 2048 | 1025 | 90.00% |

Nhận xét: khung cố định 400 mẫu → tăng N_FFT chỉ là zero-padding (nội suy phổ), không thêm thông tin nên độ chính xác như nhau. Thử nghiệm phụ (khung dài = N_FFT mẫu) cho 85.7 / 78.6 / 77.1% — khung càng dài càng làm nhoè vùng ổn định. Chi tiết: `results/bt1_fft/summary.md`.

![](results/bt1_fft/templates_NFFT512.png)
![](results/bt1_fft/confusion_best.png)

### BT2 — MFCC (N_MFCC = 13) + K-means

| Phương pháp | K | CV train (4-fold) | Test |
|---|---|---|---|
| Cơ bản (TB 28 người) | 1 | 85.71 | 92.86 |
| K-means | 2 | 87.14 | 92.86 |
| K-means | 3 | 88.57 | 88.57 |
| K-means | **4** | 84.29 | **94.29** |
| K-means | 5 | 87.14 | 94.29 |

So khớp với 5×K tâm cụm (khoảng cách Euclidean nhỏ nhất). Ma trận nhầm lẫn của K = 4 (tốt nhất): `results/bt2_mfcc_kmeans/confusion_best.png`. Chạy 5 seed K-means: K=4 đạt 94.86 ± 0.70%.

![](results/bt2_mfcc_kmeans/templates_basic.png)
![](results/bt2_mfcc_kmeans/confusion_best.png)

### BT3 — MFCC + HMM (nguyên âm)

HMM trái-phải mỗi nguyên âm, hiệp phương sai đường chéo, khởi tạo flat-start (chia đều chuỗi theo trạng thái, như HTK HInit), huấn luyện EM (Baum-Welch). Chọn mô hình bằng **4-fold CV theo người nói** trên 28 người train (27 cấu hình) → **re-train** mô hình tối ưu trên toàn bộ train → test.

| N_MFCC | nStates=3 | 4 | 5 | (CV %, nMixes = 2) |
|---|---|---|---|---|
| 13 | 87.14 | 89.29 | 86.43 | |
| 26 | **94.29** | 94.29 | 94.29 | |
| 39 | 94.29 | 90.71 | 91.43 | |

(Bảng đầy đủ 27 cấu hình: `results/bt3_mfcc_hmm/summary.md`.)

**Mô hình tối ưu: N_MFCC = 26, nStates = 3, nMixes = 2 → CV 94.29%, test 97.14%.**

![](results/bt3_mfcc_hmm/confusion_best.png)
![](results/bt3_mfcc_hmm/loglikelihood_EM.png)

Chuỗi trạng thái Viterbi trên 5 mẫu test ngẫu nhiên: `results/bt3_mfcc_hmm/viterbi/`

![](results/bt3_mfcc_hmm/viterbi/viterbi_1_34MQP_a.png)

### BT4 — MFCC39 + HMM (52 từ rời rạc)

- 20 người A..T × 52 từ = 1040 file; nhãn theo `TextLabels` (VC001 Chủ … VC052 Thổ địa).
- nStates của mỗi từ tỉ lệ với số âm vị: `nStates = max(3, s × số_âm_vị)`, s ∈ {1, 2, 3} (`results/bt4_word_hmm/vocab_nstates.csv`).
- 4-fold CV theo người nói (5 người/fold):

| nMixes | s=1 | s=2 | s=3 |
|---|---|---|---|
| 1 | 75.29 | 78.17 | 80.67 |
| 2 | 79.42 | 81.73 | **83.17** |
| 3 | 79.33 | 80.29 | 79.33 |

**Mô hình tối ưu: s = 3 trạng thái/âm vị (3–12 trạng thái/từ), nMixes = 2 → CV 83.17%.** Độ chính xác dao động mạnh theo người nói (9/20 người đạt ≥ 98%, người I chỉ 32.7%, N 53.8%) — đây là nguồn lỗi chính khi nhận dạng không phụ thuộc người nói với chỉ 15 người huấn luyện/fold. Cặp nhầm nhiều nhất: Lặp→Đọc, Một→Mục (4 lần).

![](results/bt4_word_hmm/cv_best/confusion_cv.png)
![](results/bt4_word_hmm/loglikelihood_EM.png)
![](results/bt4_word_hmm/cv_best/viterbi_fold1/viterbi_2_P20.png)

Kết quả trên tập test của GV: chạy `python src/bt4_predict.py --test data/words/test` tại buổi thi.

## 5. Tổng hợp

| BT | Đặc trưng | Mô hình | Độ chính xác |
|---|---|---|---|
| 1 | FFT (N_FFT = 512) | 1 vector mẫu / nguyên âm | 90.00% (test) |
| 2 | MFCC 13 | K-means K = 4 | 94.29% (test) |
| 3 | MFCC 26 (+Δ) | HMM 3 trạng thái, 2 Gauss | 97.14% (test) |
| 4 | MFCC 39 (+Δ+ΔΔ) | HMM 3 trạng thái/âm vị, 2 Gauss | 83.17% (CV 4-fold) |

## 6. Tài liệu tham khảo

1. Hands-on lab on Speech Processing — Frequency-domain processing, 2021.
2. K. Prahallad, *Spectrogram, Cepstrum and Mel-Frequency Analysis*, CMU.
3. Lê Vũ Công Hòa et al., *Xây dựng mô-đun điều khiển bằng giọng nói trong ứng dụng đọc báo điện tử cho người khiếm thị*, CITA 2017.
4. Ninh Khánh Duy, Nguyễn Bình Thiên, *So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh*, CITA 2021.
5. L. R. Rabiner, *A tutorial on hidden Markov models and selected applications in speech recognition*, Proc. IEEE, 1989.
6. Mã nguồn HMM trên slide học phần: https://github.com/tunghia1890/101_HMMSpeechRecognition

