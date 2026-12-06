# BT2 - Đối chiếu phương pháp cho từng bước

- Mỗi dòng chỉ thay 1 bước; chọn theo CV 4-fold trên train (không dùng test để chọn).
- Ngưỡng kết luận: chênh ≥ 3% ở cả K = 1 và K = 4 (≈ 1 file/fold) mới coi là khác biệt rõ.
- Đối chiếu số cụm K = 2..9: xem results/bt2_mfcc_kmeans/accuracy_by_K.csv và accuracy_vs_K.png

| phuong_an                           | buoc       |   cv_K1 |   cv_K4 |   test_K1 |   test_K4 | ket_luan                     |
|:------------------------------------|:-----------|--------:|--------:|----------:|----------:|:-----------------------------|
| Cấu hình nhóm: STE, Hamming, 40 Mel | —          |   85.71 |   84.29 |     92.86 |     94.29 | —                            |
| MA thay STE                         | Phân đoạn  |   85    |   84.29 |     87.14 |     92.86 | Ngang (chênh ≤ ~1 file/fold) |
| Cửa sổ chữ nhật thay Hamming        | Cửa sổ     |   88.57 |   86.43 |     91.43 |     95.71 | Ngang (chênh ≤ ~1 file/fold) |
| Cửa sổ Hann thay Hamming            | Cửa sổ     |   85    |   87.14 |     87.14 |     91.43 | Ngang (chênh ≤ ~1 file/fold) |
| 26 bộ lọc Mel                       | Bộ lọc Mel |   84.29 |   85.71 |     90    |     94.29 | Ngang (chênh ≤ ~1 file/fold) |
| 64 bộ lọc Mel                       | Bộ lọc Mel |   86.43 |   85.71 |     90    |     94.29 | Ngang (chênh ≤ ~1 file/fold) |
| Không Mel (cepstrum thường)         | Bộ lọc Mel |   67.86 |   73.57 |     70    |     77.14 | Kém rõ rệt                   |
