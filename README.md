# BT2 — Nhận dạng nguyên âm không phụ thuộc người nói dùng MFCC + K-means

| | |
|---|---|
| **Tên học phần** | Xử lý tín hiệu số |
| **Lớp học phần** | `<MÃ LỚP HP>` (K23KTMT) |
| **Giảng viên** | TS. Ninh Khánh Duy |
| **Tên đề tài** | Phân tích phổ và nhận dạng tiếng nói — Bài 2: nhận dạng nguyên âm dùng đặc trưng phổ MFCC và phân cụm K-means |
| **Người thực hiện BT2** | Nguyễn Hữu Trọng — 102240426 — GitHub `@<github-id>` |
| **Nhóm** | `<TÊN NHÓM>`: `<Họ tên – MSSV – GitHub ID của các thành viên>` |

Nhánh này chứa **toàn bộ BT2 từ đầu đến cuối**: dữ liệu, mã nguồn, kết quả.

## 1. Cấu trúc

```
NhanDangTiengNoi_BT2/
├── README.md
├── requirements.txt
├── data/Dataset_vowels/
│   ├── NguyenAmHuanLuyen-16k/   # train: 28 người × 5 nguyên âm = 140 file
│   └── NguyenAmKiemThu-16k/     # test : 14 người × 5 nguyên âm =  70 file
├── src/
│   ├── tienxuly.py         # BƯỚC A: chuẩn hoá, chia khung, STE, ngưỡng Otsu, chọn đoạn nguyên âm
│   ├── bt2_mfcc_kmeans.py  # BƯỚC B → D: 1/3 giữa, MFCC, vector TB, K-means K=1..9, Euclidean,
│   │                       #             ma trận nhầm lẫn, summary.md   ← CHẠY FILE NÀY
│   ├── vehinh.py           # MỌI HÌNH: 3 file kia `import vehinh`, xong mỗi bước gửi 2 file mẫu sang vẽ
│   └── bt2_compare.py      # đối chiếu phương pháp: MA, cửa sổ chữ nhật/Hann, 26/64/không Mel
└── results/                # tên hình bắt đầu bằng bước tạo ra nó; mỗi hình vẽ cho 2 file mẫu
    ├── A_tienxuly/         # A1_waveform, A2_chia_khung, A3_STE, A4_nguong_otsu, A5_doan_nguyen_am,
    │                       # A_tong_hop_<file> (4 ô / file)
    ├── bt2_mfcc_kmeans/    # B1_vung_on_dinh, B1_vi_sao_1_3_giua, B2_hamming_fft, B3_mfcc,
    │                       # B3_mfcc_1_khung, B3_duong_bao, B4_trung_binh_khung, B4_vector_mau_K1,
    │                       # B5_kmeans_pca, B5_vector_mau_K2..9, C_so_khop,
    │                       # D_do_chinh_xac_theo_K, D_ma_tran_nham_lan_K4 / _K1,
    │                       # predictions_K1..9.csv, accuracy_by_K.csv, summary.md
    └── bt2_compare/        # ss_A3_ste_ma_zcr, ss_A4_nguong, ss_B2_cua_so, ss_B3_mel,
                            # comparison.png/.csv, summary.md
```

## 2. Cài đặt và chạy

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/bt2_mfcc_kmeans.py     # chạy cả bước A → D, ~10 giây
python src/bt2_compare.py         # đối chiếu phương pháp, ~10 giây
python src/tienxuly.py            # (tuỳ chọn) chỉ chạy bước A
```

Hai file mẫu dùng để vẽ output từng bước khai báo ở `MAU` trong `tienxuly.py`:
`01MDA/a.wav` (file sạch) và `03MAB/u.wav` (file khó, Otsu cắt ra 6 đoạn).

## 3. Pipeline

```
.wav → A1 chuẩn hoá → A2 chia khung 25/10 ms → A3 STE (dB) → A4 ngưỡng Otsu → A5 gộp lặng < 300 ms, lấy đoạn dài nhất
     → B1 lấy 1/3 giữa → B2 Hamming + FFT 512 → B3 40 bộ lọc Mel → log → DCT → 13 MFCC
     → B4 trung bình M khung, trung bình 28 người (cơ bản)  |  B5 K-means trên mọi khung ổn định (nâng cao)
     → C1 khoảng cách Euclidean tới 5×K vector mẫu, chọn nhỏ nhất
```

| Bước | Input → Output | Nguồn |
|---|---|---|
| A1 | .wav → x[n] ∈ [−1, 1] | IIT Guwahati lab |
| A2–A5 | x[n] → đoạn nguyên âm [s, e] | Chapter 6, Lecture 6.1–6.2 |
| B1 | [s, e] → 1/3 giữa (M = 5–20 khung) | Đề mục 2a |
| B2–B3 | khung 400 mẫu → 13 hệ số MFCC | CMU slide 16–49; CITA 2021 mục 3.1 |
| B4 | M × 13 → 1 vector/file → 5 vector mẫu | Đề mục 2c, 2d |
| B5 | ≈ 260 khung × 13 / nguyên âm → K tâm | Đề phần nâng cao; CITA 2021 mục 3.1, 4.2 |
| C1 | vector test + 5×K tâm → nhãn | Đề mục 3; CITA 2021 mục 3.1 |

## 4. Kết quả

Output bắt buộc (`results/bt2_mfcc_kmeans/`):
- Nhãn dự đoán + Đúng/Sai từng file test: `predictions_K1.csv` (cơ bản), `predictions_K2..9.csv`
- 5 vector MFCC trên cùng 1 đồ thị: `B4_vector_mau_K1.png` (và `B5_vector_mau_K*.png`)
- Độ chính xác theo K: `accuracy_by_K.csv`, `D_do_chinh_xac_theo_K.png`
- Ma trận nhầm lẫn của K tốt nhất (có highlight): `D_ma_tran_nham_lan_K4.png`

| Phương pháp | K | CV train (4-fold) | Test |
|---|---|---|---|
| Cơ bản (TB 28 người) | 1 | 85.71 | 92.86 |
| K-means | 2 | 87.14 | 92.86 |
| K-means | 3 | 88.57 | 88.57 |
| K-means | **4** | 84.29 | **94.29** (5 seed: 94.86 ± 0.70) |
| K-means | 5 | 87.14 | 94.29 |
| K-means (đối chiếu) | 6 | 86.43 | 97.14 (5 seed: 95.14 ± 1.14) |
| K-means (đối chiếu) | 7 | 87.14 | 95.71 |
| K-means (đối chiếu) | 8 | 85.00 | 94.29 |
| K-means (đối chiếu) | 9 | 82.86 | 94.29 |

Theo đề, ma trận nhầm lẫn lấy K tốt nhất trong K = 2..5 → **K = 4, 94.29% (66/70)**. K = 6..9 chạy thêm để đối chiếu; CV trên train không tăng khi K > 5.

![](results/bt2_mfcc_kmeans/B4_vector_mau_K1.png)
![](results/bt2_mfcc_kmeans/D_do_chinh_xac_theo_K.png)
![](results/bt2_mfcc_kmeans/D_ma_tran_nham_lan_K4.png)

### Đối chiếu phương pháp cho từng bước (`results/bt2_compare/`)

Mỗi dòng chỉ thay 1 bước so với cấu hình nhóm; chọn theo CV trên train (1 file trong 1 fold = 2.86%).

| Phương án | Bước | CV K=1 | CV K=4 | Test K=1 | Test K=4 |
|---|---|---|---|---|---|
| **Cấu hình nhóm: STE, Hamming, 40 Mel** | — | 85.71 | 84.29 | 92.86 | 94.29 |
| MA thay STE | Phân đoạn | 85.00 | 84.29 | 87.14 | 92.86 |
| Cửa sổ chữ nhật | Cửa sổ | 88.57 | 86.43 | 91.43 | 95.71 |
| Cửa sổ Hann | Cửa sổ | 85.00 | 87.14 | 87.14 | 91.43 |
| 26 bộ lọc Mel | Bộ lọc Mel | 84.29 | 85.71 | 90.00 | 94.29 |
| 64 bộ lọc Mel | Bộ lọc Mel | 86.43 | 85.71 | 90.00 | 94.29 |
| Không Mel (cepstrum thường) | Bộ lọc Mel | 67.86 | 73.57 | 70.00 | 77.14 |

![](results/bt2_compare/comparison.png)

## 5. Tài liệu tham khảo

1. Đề thi CK K23KTMT — Bài 2.
2. Ninh Khánh Duy, Chapter 6 — Speech Signal Processing (Lecture 6.1–6.3).
3. K. Prahallad, Spectrogram, Cepstrum and Mel-Frequency Analysis, CMU (slide 16–49).
4. Ninh Khánh Duy, Nguyễn Bình Thiên, So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh, CITA 2021.
5. Hands-on lab on Speech Processing — Time-domain / Frequency-domain processing, 2021.
6. Short-Term Frequency Domain Processing of Speech, IIT Guwahati Virtual Lab.
