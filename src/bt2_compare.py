"""
BT2 - Đối chiếu các phương pháp thường dùng cho từng bước của pipeline (theo yêu cầu GV).

  - Phân đoạn : STE (nhóm)  vs  MA
  - Cửa sổ    : Hamming (nhóm)  vs  chữ nhật  vs  Hann
  - Bộ lọc Mel: 40 (nhóm)  vs  26  vs  64  vs  không Mel (cepstrum thường)
Mỗi phương án đo 4 số: CV 4-fold theo người nói trên tập train (K = 1 và K = 4)
và độ chính xác trên tập test (K = 1 và K = 4).

Chạy:  python src/bt2_compare.py      (khoảng 2-3 phút)
Kết quả: results/bt2_compare/
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scipy.signal as sg
from tienxuly import (TRAIN_DIR, TEST_DIR, DATA_DIR, RESULTS_DIR, MAU, list_vowel_files, ensure_dir,
                      load_wav, segment_speech, ten_mau, frame_signal, short_time_energy)
from bt2_mfcc_kmeans import (vowel_mfcc_frames, templates_basic, templates_kmeans, recognize, acc_of,
                             doan_on_dinh, mfcc_tu_doan, N_FFT, FRAME_LEN, SR)
import vehinh

OUT = ensure_dir(os.path.join(RESULTS_DIR, "bt2_compare"))

# (tên phương án, bước bị thay, tham số cho vowel_mfcc_frames)
VARIANTS = [
    ("Cấu hình nhóm: STE, Hamming, 40 Mel", "—", {}),
    ("MA thay STE", "Phân đoạn", dict(seg_feature="ma")),
    ("Cửa sổ chữ nhật thay Hamming", "Cửa sổ", dict(window="boxcar")),
    ("Cửa sổ Hann thay Hamming", "Cửa sổ", dict(window="hann")),
    ("26 bộ lọc Mel", "Bộ lọc Mel", dict(n_mels=26)),
    ("64 bộ lọc Mel", "Bộ lọc Mel", dict(n_mels=64)),
    ("Không Mel (cepstrum thường)", "Bộ lọc Mel", dict(feature="cep")),
]


def make(K):
    return (lambda tr, F: templates_basic(tr, F)) if K == 1 else (lambda tr, F: templates_kmeans(tr, F, K, 0))


def cv_acc(train, F, K):
    speakers = sorted(set(s for _, s, _ in train))
    folds = [speakers[i::4] for i in range(4)]          # cùng cách chia fold với bt2_mfcc_kmeans.py
    accs = []
    for fs in folds:
        tr = [t for t in train if t[1] not in fs]
        va = [t for t in train if t[1] in fs]
        C, lab = make(K)(tr, F)
        accs.append(acc_of(recognize(C, lab, va, F)))
    return np.mean(accs)


def test_acc(train, test, F, K):
    C, lab = make(K)(train, F)
    return acc_of(recognize(C, lab, test, F))


def minh_hoa(mau_paths):
    """Vẽ output của từng bước bị thay cho 2 file mẫu."""
    a3, a4, b2, b3 = [], [], [], []
    off = (N_FFT - FRAME_LEN) // 2                      # khung librosa thật sự dùng (giữa 512 mẫu)
    fq = np.fft.rfftfreq(N_FFT, 1 / SR)
    for p in mau_paths:
        x, sr = load_wav(p)
        ten = ten_mau(p)
        # A3: STE vs MA
        d = {}
        for k in ("ste", "ma"):
            s_, e_, det = segment_speech(x, sr, return_details=True, feature=k)
            d[k] = dict(ls=det["log_ste"], thr=det["thr"], s=s_, e=e_)
            hop, fl = det["hop"], det["fl"]
        fr_all = frame_signal(x, fl, hop)
        zcr = np.sum(np.abs(np.diff(np.sign(fr_all), axis=1)), axis=1) / 2 / fl
        a3.append(dict(ten=ten, sr=sr, x=x, hop=hop, fl=fl, zcr=zcr, **d))
        # A4: 3 cách đặt ngưỡng trên cùng log-STE
        ste, _, _ = short_time_energy(x, sr)
        ls = d["ste"]["ls"]
        a4.append(dict(ten=ten, sr=sr, hop=hop, fl=fl, ls=ls,
                       nguong={"Otsu (nhóm chọn)": d["ste"]["thr"],
                               "mean(E)/2": 10 * np.log10(np.mean(ste) / 2),
                               "cố định max − 20 dB": ls.max() - 20}))
        # B2: 3 cửa sổ trên cùng 1 khung
        s_, e_ = segment_speech(x, sr)
        seg, _, _ = doan_on_dinh(x, s_, e_)
        fr = seg[off:off + FRAME_LEN]
        spectra = {ten_w: 10 * np.log10(np.abs(np.fft.rfft(fr * sg.get_window(w, FRAME_LEN), N_FFT)) ** 2 + 1e-10)
                   for ten_w, w in [("Hamming (nhóm)", "hamming"), ("Chữ nhật", "boxcar"), ("Hann", "hann")]}
        b2.append(dict(ten=ten, fq=fq, spectra=spectra))
        # B3: vector file theo số bộ lọc Mel
        vecs = {"40 Mel (nhóm)": mfcc_tu_doan(x, s_, e_).mean(0),
                "26 Mel": mfcc_tu_doan(x, s_, e_, n_mels=26).mean(0),
                "64 Mel": mfcc_tu_doan(x, s_, e_, n_mels=64).mean(0),
                "Không Mel": mfcc_tu_doan(x, s_, e_, feature="cep").mean(0)}
        b3.append(dict(ten=ten, vecs=vecs))
    vehinh.ve_ss_ste_ma_zcr(a3, os.path.join(OUT, "ss_A3_ste_ma_zcr.png"))
    vehinh.ve_ss_nguong(a4, os.path.join(OUT, "ss_A4_nguong.png"))
    vehinh.ve_ss_cua_so(b2, os.path.join(OUT, "ss_B2_cua_so.png"))
    vehinh.ve_ss_mel(b3, os.path.join(OUT, "ss_B3_mel.png"))


def main():
    minh_hoa([os.path.join(DATA_DIR, m) for m in MAU])
    train, test = list_vowel_files(TRAIN_DIR), list_vowel_files(TEST_DIR)
    rows = []
    for name, step, kw in VARIANTS:
        F = {p: vowel_mfcc_frames(p, 13, **kw) for p, _, _ in train + test}
        r = dict(phuong_an=name, buoc=step,
                 cv_K1=round(cv_acc(train, F, 1), 2), cv_K4=round(cv_acc(train, F, 4), 2),
                 test_K1=round(test_acc(train, test, F, 1), 2), test_K4=round(test_acc(train, test, F, 4), 2))
        rows.append(r)
        print(f"{name:38s} CV {r['cv_K1']:6.2f}/{r['cv_K4']:6.2f} | test {r['test_K1']:6.2f}/{r['test_K4']:6.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "comparison.csv"), index=False, encoding="utf-8-sig")

    base = df.iloc[0]
    for c in ["cv_K1", "cv_K4", "test_K1", "test_K4"]:
        df[f"d_{c}"] = (df[c] - base[c]).round(2)

    def verdict(r):
        if r.name == 0:
            return "—"
        d = [r.d_cv_K1, r.d_cv_K4]                      # quyết định theo CV
        if max(d) <= -3:
            return "Kém rõ rệt"
        if min(d) >= 3:
            return "Tốt hơn rõ rệt"
        return "Ngang (chênh ≤ ~1 file/fold)"
    df["ket_luan"] = df.apply(verdict, axis=1)

    vehinh.ve_doi_chieu(df, os.path.join(OUT, "comparison.png"))

    show = df[["phuong_an", "buoc", "cv_K1", "cv_K4", "test_K1", "test_K4", "ket_luan"]]
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# BT2 - Đối chiếu phương pháp cho từng bước\n\n")
        f.write("- Mỗi dòng chỉ thay 1 bước; chọn theo CV 4-fold trên train (không dùng test để chọn).\n")
        f.write("- Ngưỡng kết luận: chênh ≥ 3% ở cả K = 1 và K = 4 (≈ 1 file/fold) mới coi là khác biệt rõ.\n")
        f.write("- Đối chiếu số cụm K = 2..9: xem results/bt2_mfcc_kmeans/accuracy_by_K.csv và accuracy_vs_K.png\n\n")
        f.write(show.to_markdown(index=False) + "\n")
    print("\n" + show.to_string(index=False))


if __name__ == "__main__":
    main()
