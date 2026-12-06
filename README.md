# BT1 — Nhận dạng nguyên âm dùng đặc trưng phổ FFT

| | |
|---|---|
| **Tên học phần** | Xử lý tín hiệu số |
| **Lớp học phần** | `<MÃ LỚP HP>` (K23KTMT) |
| **Giảng viên** | TS. Ninh Khánh Duy |
| **Tên đề tài** | Phân tích phổ và nhận dạng tiếng nói — Bài 1: nhận dạng nguyên âm dùng đặc trưng phổ FFT |
| **Người thực hiện BT1** | `<Họ tên>` |
| **Nhóm** | `<4>`: `<Họ tên – MSSV – GitHub ID của các thành viên>` |


## 1. Cấu trúc
NhanDangTiengNoi_BT1/
├── README.md
├── requirements.txt
├── data/Dataset_vowels/
│ ├── NguyenAmHuanLuyen-16k/ # train: 28 người × 5 nguyên âm = 140 file
│ └── NguyenAmKiemThu-16k/ # test : 14 người × 5 nguyên âm = 70 file
├── src/
│ ├── tienxuly.py # BƯỚC A: chuẩn hoá, chia khung, STE, ngưỡng Otsu, chọn đoạn nguyên âm
│ ├── bt1_fft.py # BƯỚC B → D: 1/3 giữa, FFT, vector TB, chuẩn hoá L2, Euclidean,
│ │ # ma trận nhầm lẫn, phân tích lỗi ← CHẠY FILE NÀY
│ ├── features.py # Các hàm trích xuất đặc trưng FFT và chuẩn hoá L2
│ └── vehinh.py # MỌI HÌNH: vẽ phổ tín hiệu, vector mẫu, ma trận nhầm lẫn
└── results/ # tên hình bắt đầu bằng bước tạo ra nó; mỗi hình vẽ cho 2 file mẫu
├── A_tienxuly/ # A1_waveform, A2_chia_khung, A3_STE, A4_nguong_otsu, A5_doan_nguyen_am
└── bt1_fft/ # B1_vung_on_dinh, B2_hamming_fft, B3_chuan_hoa_L2,

B4_vector_mau, D_do_chinh_xac_theo_NFFT,
D_ma_tran_nham_lan_512, E_phan_tich_loi, predictions.csv
text

## 2. Cài đặt và chạy

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/bt1_fft.py             # chạy cả bước A → D, ~10 giây
python src/tienxuly.py            # (tuỳ chọn) chỉ chạy bước A
Hai file mẫu dùng để vẽ output từng bước khai báo ở MAU trong tienxuly.py:
01MDA/a.wav (file sạch) và 03MAB/u.wav (file khó, Otsu cắt ra 6 đoạn).

3. Pipeline
text
.wav → A1 chuẩn hoá → A2 chia khung 25/10 ms → A3 STE (dB) → A4 ngưỡng Otsu → A5 gộp lặng < 300 ms, lấy đoạn dài nhất
     → B1 lấy 1/3 giữa → B2 Hamming + FFT (N_FFT = 512 / 1024 / 2048) → B3 Chuẩn hoá L2 (chia cho chuẩn vector)
     → B4 trung bình M khung (M = 5-20) → 1 vector/file → trung bình 28 người → 5 vector mẫu
     → C1 khoảng cách Euclidean tới 5 vector mẫu, chọn nhỏ nhất
Bước	Input → Output	Nguồn
A1	.wav → x[n] ∈ [−1, 1]	IIT Guwahati lab
A2–A5	x[n] → đoạn nguyên âm [s, e]	Chapter 6, Lecture 6.1–6.2
B1	[s, e] → 1/3 giữa (M = 5–20 khung)	Đề mục 2a
B2	khung 400 mẫu × Hamming → |X(k)|: 257 / 513 / 1025 điểm	Đề mục 2b
B3	vector độ dài 1 (chỉ còn hình dạng)	Đề mục 2c
B4	M vector → 1 vector/file → 5 vector mẫu	Đề mục 2d
C1	vector test + 5 mẫu → nhãn (khoảng cách nhỏ nhất)	Đề mục 3
Lựa chọn phương pháp (từ Slide 6)
Khâu	Phương pháp, tham số	Vì sao chọn, không chọn cách khác
Vùng ổn định	1/3 giữa nguyên âm	Đầu và cuối nguyên âm đang chuyển tiếp; ở giữa miệng giữ nguyên hình dạng nên phổ ổn định nhất
Khung, cửa sổ	400 mẫu (25 ms), Hamming, zero-pad tới N_FFT	Cửa sổ nhất gây rò rỉ phổ. Khung dài = N_FFT cho CV 85.0 / 80.0 / 79.3%, kém hơn khung 25 ms
FFT	numpy.fft.rfft, N_FFT 512 / 1024 / 2048	Hàm thư viện như đề cho phép; rfft chỉ trả nửa phổ không trùng lặp
Chuẩn hoá	Chia mỗi vector cho chuẩn L2	Bỏ ảnh hưởng nói to/nhỏ. CV 4-fold trên train: có L2 87.86%, không chuẩn hoá 82.14%
So khớp	Euclidean tới 5 vector mẫu, lấy nhỏ nhất	Đúng mô hình tìm kiếm [4]; vector đã chuẩn hoá nên Euclidean tương đương so góc giữa 2 phổ
4. Kết quả
Output bắt buộc (results/bt1_fft/):

Nhãn dự đoán + Đúng/Sai từng file test: predictions.csv

5 vector đặc trưng FFT trên cùng 1 đồ thị (N_FFT = 512): B4_vector_mau.png

Độ chính xác theo N_FFT: D_do_chinh_xac_theo_NFFT.png

Ma trận nhầm lẫn của N_FFT tốt nhất (có highlight): D_ma_tran_nham_lan_512.png

Phân tích lỗi (7 file nhận sai): E_phan_tich_loi.png

N_FFT	Số chiều	CV train (4-fold)	Test (70 file)
512	257	87.86%	90.00% (63/70)
1024	513	87.86%	90.00%
2048	1025	87.86%	90.00%
Thử nghiệm phụ: Không chuẩn hoá L2 (82.86%); Khung dài = N_FFT (85.71 / 78.57 / 77.14%).
Kết luận: Ba N_FFT bằng nhau nên chọn N_FFT nhỏ nhất (512) cho ma trận nhầm lẫn vì ít chiều, nhanh nhất.

Phân tích lỗi
Các cặp nguyên âm dễ nhầm lẫn: /a/, /e/, /o/, /u/ nhận đúng nhiều nhất (13/14). Cặp /i/ ít đúng nhất (11/14). Đa số lỗi là /i/ bị nhận thành /u/ (3 lần).

Lý do: Phổ FFT thô giữ các gai hài âm (cao độ riêng của mỗi người) → người có cao độ khác mẫu bị khớp nhầm. Đây là lý do BT2 đổi sang trích xuất đặc trưng MFCC để khắc phục nhược điểm này.

Hình ảnh kết quả chạy thực tế
1. Vector đặc trưng FFT của 5 nguyên âm (N_FFT = 512)
https://results/bt1_fft/B4_vector_mau.png

2. Ma trận nhầm lẫn (N_FFT = 512)
https://results/bt1_fft/D_ma_tran_nham_lan_512.png

3. Phân tích các file nhận sai
https://results/bt1_fft/E_phan_tich_loi.png

5. Tài liệu tham khảo
Đề thi CK K23KTMT — Bài 1.

Ninh Khánh Duy, Chapter 6 — Speech Signal Processing (Lecture 6.1–6.3).

K. Prahallad, Spectrogram, Cepstrum and Mel-Frequency Analysis, CMU.

Ninh Khánh Duy, Nguyễn Bình Thiên, So sánh hai phương pháp dùng đường bao phổ và ảnh phổ trong tìm kiếm âm thanh, CITA 2021.

Hands-on lab on Speech Processing — Time-domain / Frequency-domain processing, 2021.