"""
BT1 - Nhận dạng nguyên âm không phụ thuộc người nói dùng đặc trưng phổ FFT.

Thuật toán (mô hình so khớp mẫu như bài toán tìm kiếm âm thanh - TLTK [4]):
 1. Phân đoạn nguyên âm / khoảng lặng (STE + ngưỡng Otsu)              -> common.py
 2. Trích xuất vector đặc trưng FFT của 5 nguyên âm từ tập huấn luyện:
    a. Vùng ổn định = 1/3 giữa của nguyên âm (M khung)
    b. FFT của mỗi khung, N_FFT = 512 / 1024 / 2048 (numpy.fft.rfft)
    c. Vector của 1 nguyên âm / 1 người = trung bình M vector FFT
    d. Vector của 1 nguyên âm / nhiều người = trung bình các vector của 28 người
 3. So khớp: khoảng cách Euclidean tới 5 vector mẫu, chọn khoảng cách nhỏ nhất.

Chạy:  python src/bt1_fft.py
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (VOWELS, SR, TRAIN_DIR, TEST_DIR, RESULTS_DIR, list_vowel_files,
                    confusion, plot_confusion, cm_markdown, ensure_dir, plot_segmentation)
from features import vowel_fft_vector, FRAME_LEN

N_FFTS = [512, 1024, 2048]
OUT = ensure_dir(os.path.join(RESULTS_DIR, "bt1_fft"))
COLORS = ["#e63946", "#f4a261", "#2a9d8f", "#457b9d", "#6a4c93"]


def build_templates(train_items, n_fft, **kw):
    per_speaker = {v: [] for v in VOWELS}                    # bước 2c
    for path, spk, v in train_items:
        per_speaker[v].append(vowel_fft_vector(path, n_fft, **kw))
    return np.stack([np.mean(per_speaker[v], axis=0) for v in VOWELS])   # bước 2d -> 5 x D


def recognize(templates, test_items, n_fft, **kw):
    rows = []
    for path, spk, v in test_items:
        f = vowel_fft_vector(path, n_fft, **kw)
        d = np.linalg.norm(templates - f, axis=1)            # 5 khoảng cách Euclidean
        pred = VOWELS[int(np.argmin(d))]
        rows.append(dict(file=os.path.relpath(path, os.path.dirname(TEST_DIR)), speaker=spk,
                         label=v, pred=pred, result="Đúng" if pred == v else "Sai",
                         **{f"d_{u}": round(float(x), 5) for u, x in zip(VOWELS, d)}))
    return pd.DataFrame(rows)


def plot_templates(templates, n_fft, out_png, acc):
    freqs = np.fft.rfftfreq(n_fft, 1 / SR)
    fig, ax = plt.subplots(2, 1, figsize=(11, 7))
    for i, v in enumerate(VOWELS):
        ax[0].plot(freqs, templates[i], color=COLORS[i], lw=1.2, label=f"/{v}/")
        ax[1].plot(freqs, 20 * np.log10(templates[i] + 1e-6), color=COLORS[i], lw=1.0, label=f"/{v}/")
    ax[0].set_xlim(0, 4000)
    ax[0].set_title(f"BT1 - 5 vector đặc trưng FFT (N_FFT = {n_fft}, {len(freqs)} điểm 0..8 kHz) "
                    f"- độ chính xác test = {acc:.2f}%")
    ax[0].set_ylabel("|X(f)| (chuẩn hoá L2)")
    ax[0].set_xlabel("Tần số (Hz) - phóng to 0..4 kHz")
    ax[1].set_xlim(0, SR / 2)
    ax[1].set_ylabel("dB")
    ax[1].set_xlabel("Tần số (Hz) - toàn dải, thang dB")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(ncol=5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main():
    train, test = list_vowel_files(TRAIN_DIR), list_vowel_files(TEST_DIR)
    print(f"Train: {len(train)} file ({len(set(s for _, s, _ in train))} người) | "
          f"Test: {len(test)} file ({len(set(s for _, s, _ in test))} người)")

    # Hình minh hoạ phân đoạn (thuật toán 1)
    seg_dir = ensure_dir(os.path.join(RESULTS_DIR, "segmentation"))
    for path, spk, v in [train[0], train[7], test[3], test[-1]]:
        plot_segmentation(path, os.path.join(seg_dir, f"{spk}_{v}.png"))

    summary, results = [], {}
    for n_fft in N_FFTS:
        t0 = time.time()
        T = build_templates(train, n_fft)
        df = recognize(T, test, n_fft)
        acc = (df.result == "Đúng").mean() * 100
        results[n_fft] = (T, df, acc)
        df.to_csv(os.path.join(OUT, f"predictions_NFFT{n_fft}.csv"), index=False, encoding="utf-8-sig")
        plot_templates(T, n_fft, os.path.join(OUT, f"templates_NFFT{n_fft}.png"), acc)
        per_v = df.groupby("label").apply(lambda g: (g.result == "Đúng").mean() * 100, include_groups=False)
        summary.append(dict(N_FFT=n_fft, dim=T.shape[1], accuracy=round(acc, 2),
                            **{f"/{v}/": round(per_v[v], 1) for v in VOWELS}))
        print(f"N_FFT={n_fft:5d}  dim={T.shape[1]:5d}  acc={acc:6.2f}%  ({time.time() - t0:.1f}s)")

    # Bảng phụ: chọn cách chuẩn hoá / độ dài khung bằng 4-fold CV theo người nói TRÊN TẬP TRAIN
    # (không dùng tập test để chọn), sau đó mới báo cáo kết quả test để đối chiếu.
    speakers = sorted(set(s for _, s, _ in train))
    folds = [speakers[i::4] for i in range(4)]
    ablation = []
    for n_fft in N_FFTS:
        for name, kw in [("Khung 25 ms, chuẩn hoá L2 (chọn)", {}),
                         ("Khung 25 ms, không chuẩn hoá", dict(normalize=None)),
                         ("Khung = N_FFT mẫu, chuẩn hoá L2", dict(frame_len=n_fft, hop=n_fft // 4))]:
            cv = []
            for fs in folds:
                T = build_templates([t for t in train if t[1] not in fs], n_fft, **kw)
                d = recognize(T, [t for t in train if t[1] in fs], n_fft, **kw)
                cv.append((d.result == "Đúng").mean() * 100)
            T = build_templates(train, n_fft, **kw)
            df = recognize(T, test, n_fft, **kw)
            ablation.append(dict(N_FFT=n_fft, variant=name, cv_train=round(np.mean(cv), 2),
                                 test=round((df.result == "Đúng").mean() * 100, 2)))
    abl = pd.DataFrame(ablation).pivot(index="variant", columns="N_FFT", values=["cv_train", "test"])

    sm = pd.DataFrame(summary)
    sm.to_csv(os.path.join(OUT, "accuracy_by_NFFT.csv"), index=False)
    abl.to_csv(os.path.join(OUT, "ablation.csv"))
    best = int(sm.loc[sm.accuracy.idxmax(), "N_FFT"])           # hoà -> chọn N_FFT nhỏ nhất
    T, df, acc = results[best]
    cm = confusion(df.label, df.pred, VOWELS)
    plot_confusion(cm, VOWELS, os.path.join(OUT, "confusion_best.png"),
                   f"BT1 - FFT, N_FFT = {best} (tốt nhất)")
    md_cm, info = cm_markdown(cm, VOWELS)

    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# BT1 - Kết quả nhận dạng nguyên âm dùng đặc trưng FFT\n\n")
        f.write(f"- Train: {len(train)} file, Test: {len(test)} file\n")
        f.write(f"- Khung {FRAME_LEN} mẫu (25 ms), dịch 10 ms, cửa sổ Hamming, |FFT| chuẩn hoá L2, "
                f"số chiều = N_FFT/2+1 (phổ đối xứng)\n\n")
        f.write("## Độ chính xác theo N_FFT (%)\n\n" + sm.to_markdown(index=False) + "\n\n")
        f.write("## Thử nghiệm phụ (%) - chọn cấu hình theo CV 4-fold trên tập train\n\n" + abl.to_markdown() + "\n\n")
        f.write(f"## Ma trận nhầm lẫn - N_FFT = {best} ({acc:.2f}%)\n\n{md_cm}\n\n")
        f.write("- ✅ Nhận dạng đúng nhiều nhất: " + ", ".join(f"/{VOWELS[k]}/" for k in info["best_all"])
                + f" ({info['best_rate'] * 100:.1f}%)\n")
        f.write(f"- ⚠️ Nhận dạng đúng ít nhất: /{VOWELS[info['worst']]}/ ({info['worst_rate'] * 100:.1f}%)\n")
        i, j = info["confused"]
        f.write(f"- ❌ Nhầm nhiều nhất: /{VOWELS[i]}/ → /{VOWELS[j]}/ ({info['confused_count']} lần)\n")
    print("\n" + sm.to_string(index=False))
    print("\n" + abl.to_string())
    print(f"\nBest N_FFT = {best}\n{cm}")


if __name__ == "__main__":
    main()
