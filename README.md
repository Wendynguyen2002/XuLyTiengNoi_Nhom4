# BT1 — Nhận dạng nguyên âm không phụ thuộc người nói dùng đặc trưng phổ FFT

Cài đặt Python cho **BT1** thuộc học phần *Phân tích phổ và nhận dạng tiếng nói*: phân đoạn nguyên âm / khoảng lặng (STE + ngưỡng Otsu), trích xuất vector đặc trưng phổ biên độ FFT trên vùng ổn định (1/3 giữa) và phân lớp 5 nguyên âm bằng khoảng cách Euclidean tới 5 vector mẫu.

## 1. Cấu trúc thư mục

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── common.py                      # đọc file wav, phân đoạn STE + Otsu, vùng ổn định, confusion matrix
│   ├── features.py                    # trích xuất vector đặc trưng FFT (vowel_fft_vector)
│   └── bt1_fft.py                     # xây dựng vector mẫu, nhận dạng test, CV 4-fold & xuất báo cáo
└── results/
    ├── segmentation/                  # hình minh hoạ phân đoạn nguyên âm
    └── bt1_fft/
        ├── summary.md                 # báo cáo tổng hợp sinh tự động
        ├── accuracy_by_NFFT.csv       # độ chính xác và độ chi tiết từng nguyên âm theo N_FFT
        ├── ablation.csv               # bảng so sánh CV 4-fold trên train & test theo biến thể
        ├── predictions_NFFT512.csv    # kết quả dự đoán từng file test (N_FFT = 512)
        ├── predictions_NFFT1024.csv   # kết quả dự đoán từng file test (N_FFT = 1024)
        ├── predictions_NFFT2048.csv   # kết quả dự đoán từng file test (N_FFT = 2048)
        ├── templates_NFFT512.png      # đồ thị 5 vector mẫu FFT (N_FFT = 512)
        ├── templates_NFFT1024.png     # đồ thị 5 vector mẫu FFT (N_FFT = 1024)
        ├── templates_NFFT2048.png     # đồ thị 5 vector mẫu FFT (N_FFT = 2048)
        └── confusion_best.png         # ma trận nhầm lẫn của cấu hình N_FFT tốt nhất