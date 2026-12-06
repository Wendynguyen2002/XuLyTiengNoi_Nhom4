# Bài 3 — Nhận dạng nguyên âm bằng MFCC và HMM

Nhánh BT3_KhoiNguyen lưu phiên bản Bài 3 trước khi sửa các vấn đề được phát hiện khi kiểm tra.

## Dữ liệu và mã nguồn

- `data/Dataset_vowels/NguyenAmHuanLuyen-16k/`: 28 người, 140 file train.
- `data/Dataset_vowels/NguyenAmKiemThu-16k/`: 14 người, 70 file test.
- `src/bt3_mfcc_hmm.py`: chọn mô hình bằng CV, huấn luyện lại và kiểm thử.
- `src/common.py`, `src/features.py`, `src/hmm_utils.py`: mã dùng chung mà Bài 3 sử dụng.
- `models/bt3/best_models.pkl`: mô hình đã huấn luyện.
- `results/bt3_mfcc_hmm/`: bảng 27 cấu hình, dự đoán từng file, confusion matrix, hội tụ EM và Viterbi trên 5 mẫu test ngẫu nhiên.

Các file mã dùng chung có thể chứa thêm hàm tiện ích cho bài khác; chúng được giữ nguyên để bảo toàn phiên bản hiện tại.

## Cài đặt và chạy

```bash
pip install -r requirements.txt
python src/bt3_mfcc_hmm.py
```

Chạy đủ 27 cấu hình để xuất kết quả đầy đủ. Tuỳ chọn `--quick` chỉ dùng để chạy thử; `--jobs 2` giới hạn số tác vụ song song.

## BT3 — MFCC + HMM (nguyên âm)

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

## Tham khảo

Mã nguồn HMM được ghi nhận trong bài: https://github.com/tunghia1890/101_HMMSpeechRecognition
