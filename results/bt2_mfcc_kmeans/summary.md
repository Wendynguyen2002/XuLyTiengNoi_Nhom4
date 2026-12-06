# BT2 - Nhận dạng nguyên âm dùng MFCC (N_MFCC = 13) + K-means

- MFCC: librosa, khung 25 ms, dịch 10 ms, Hamming, n_fft 512, 40 bộ lọc Mel, 13 hệ số c0..c12
- K-means: sklearn KMeans (n_init = 10) trên tất cả khung ổn định của 28 người / nguyên âm
- test_seed0: kết quả chính (random_state = 0); test_mean ± std: 5 seed khác nhau

## Độ chính xác theo K (%)

| method                                   |   K |   cv_train |   test_seed0 |   test_mean |   test_std |
|:-----------------------------------------|----:|-----------:|-------------:|------------:|-----------:|
| Cơ bản (TB 28 người, 1 vector/nguyên âm) |   1 |      85.71 |        92.86 |       92.86 |       0    |
| K-means                                  |   2 |      87.14 |        92.86 |       92.86 |       0    |
| K-means                                  |   3 |      88.57 |        88.57 |       88.57 |       0    |
| K-means                                  |   4 |      84.29 |        94.29 |       94.86 |       0.7  |
| K-means                                  |   5 |      87.14 |        94.29 |       94.57 |       0.57 |
| K-means                                  |   6 |      86.43 |        97.14 |       95.14 |       1.14 |
| K-means                                  |   7 |      87.14 |        95.71 |       94.57 |       1.07 |
| K-means                                  |   8 |      85    |        94.29 |       94.86 |       0.7  |
| K-means                                  |   9 |      82.86 |        94.29 |       93.14 |       1.07 |

- Theo đề (K = 2..5): K tốt nhất = 4. Trong K = 2..9: K tốt nhất = 6 (hoà thì lấy K nhỏ hơn). Đồ thị: D_do_chinh_xac_theo_K.png

## Ma trận nhầm lẫn - K = 4 (94.29%)

| Nhãn đúng \ Dự đoán | /a/ | /e/ | /i/ | /o/ | /u/ |
|---|---|---|---|---|---|
| /a/ | 13 | 0 | 0 | 1 | 0 |
| /e/ | **2** ❌ | **12** ⚠️ | 0 | 0 | 0 |
| /i/ | 0 | 0 | 13 | 0 | 1 |
| /o/ | 0 | 0 | 0 | **14** ✅ | 0 |
| /u/ | 0 | 0 | 0 | 0 | **14** ✅ |

- ✅ Nhận dạng đúng nhiều nhất: /o/, /u/ (100.0%)
- ⚠️ Nhận dạng đúng ít nhất: /e/ (85.7%)
- ❌ Nhầm nhiều nhất: /e/ → /a/ (2 lần)

## File test nhận sai

| file                            | label   | pred   |
|:--------------------------------|:--------|:-------|
| NguyenAmKiemThu-16k\34MQP\e.wav | e       | a      |
| NguyenAmKiemThu-16k\35MMQ\a.wav | a       | o      |
| NguyenAmKiemThu-16k\39MTS\e.wav | e       | a      |
| NguyenAmKiemThu-16k\39MTS\i.wav | i       | u      |

## Tham khảo: K = 6 (97.14%, ngoài phạm vi đề)

| Nhãn đúng \ Dự đoán | /a/ | /e/ | /i/ | /o/ | /u/ |
|---|---|---|---|---|---|
| /a/ | **13** ⚠️ | 0 | 0 | **1** ❌ | 0 |
| /e/ | 1 | 13 | 0 | 0 | 0 |
| /i/ | 0 | 0 | **14** ✅ | 0 | 0 |
| /o/ | 0 | 0 | 0 | **14** ✅ | 0 |
| /u/ | 0 | 0 | 0 | 0 | **14** ✅ |

- 5 seed: K = 6: 95.14 ± 1.14  |  K = 4: 94.86 ± 0.70
- CV train: K = 6: 86.43  |  K = 4: 84.29
- File sai: NguyenAmKiemThu-16k\35MMQ\a.wav → /o/, NguyenAmKiemThu-16k\39MTS\e.wav → /a/
