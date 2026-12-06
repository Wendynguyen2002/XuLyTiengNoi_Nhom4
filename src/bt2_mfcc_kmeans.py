
import os
import sys
import numpy as np
import pandas as pd
import librosa
import scipy.fftpack as fp
import scipy.signal as sg
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tienxuly import (SR, VOWELS, TRAIN_DIR, TEST_DIR, DATA_DIR, RESULTS_DIR, MAU, ensure_dir,
                      list_vowel_files, load_wav, frame_signal, segment_speech, chay_buoc_A, ten_mau)
import vehinh


# CẤU HÌNH

N_MFCC = 13                      # số hệ số MFCC (đề cố định 13)
FRAME_LEN = int(SR * 0.025)      # khung 25 ms = 400 mẫu
HOP_LEN = int(SR * 0.010)        # dịch 10 ms  = 160 mẫu
N_FFT = 512                      # FFT 512 điểm -> 257 điểm phổ
N_MELS = 40                      # số bộ lọc Mel
KS_DE = [2, 3, 4, 5]             # 4 giá trị K đề yêu cầu
KS = KS_DE + [6, 7, 8, 9]        # thêm K = 6..9 để đối chiếu
SEEDS = [0, 1, 2, 3, 4]          # K-means phụ thuộc khởi tạo -> chạy 5 seed để xem độ ổn định
OUT = ensure_dir(os.path.join(RESULTS_DIR, "bt2_mfcc_kmeans"))


def _png(name):
    return os.path.join(OUT, name)


# B1. VÙNG ỔN ĐỊNH

def stable_region(start, end):
    """B1: chia đoạn nguyên âm [start, end] thành 3 phần bằng nhau, lấy phần giữa."""
    L = end - start
    return start + L // 3, start + 2 * L // 3


def doan_on_dinh(x, s, e):
    """B1 -> trả về (đoạn tín hiệu dùng để tính MFCC, a, b)."""
    a, b = stable_region(s, e)
    seg = x[a:b]
    if len(seg) < FRAME_LEN + 2 * HOP_LEN:                   # vùng quá ngắn -> lấy 3 khung quanh tâm
        c = (a + b) // 2
        L = FRAME_LEN + 2 * HOP_LEN
        a = max(0, c - L // 2)
        b = a + L
        seg = x[a:b]
    return seg, a, b



# B2, B3. MFCC

def mfcc_matrix(y, n_mfcc=N_MFCC, window="hamming", n_mels=N_MELS):
    """
    B2 + B3 cho mọi khung của đoạn tín hiệu y -> ma trận T x 13.
    librosa.feature.mfcc làm bên trong, cho từng khung 400 mẫu:
      B2  nhân cửa sổ Hamming -> đệm lên 512 mẫu -> FFT -> |X(k)|^2 (257 điểm)
      B3  40 bộ lọc tam giác thang Mel -> log (dB) -> DCT -> giữ 13 hệ số đầu (c0..c12)
    window / n_mels: tham số tuỳ chọn, chỉ dùng khi đối chiếu (bt2_compare.py).
    """
    M = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=n_mfcc, n_fft=N_FFT,
                             win_length=FRAME_LEN, hop_length=HOP_LEN,
                             window=window, n_mels=n_mels, center=False)
    return M.T


def plain_cepstrum_matrix(y, n_ceps=N_MFCC, window="hamming"):
    """Cepstrum thường, KHÔNG qua Mel - chỉ để đối chiếu: |FFT|^2 -> log -> DCT -> 13 hệ số."""
    w = np.hamming(FRAME_LEN) if window == "hamming" else np.ones(FRAME_LEN)
    frames = frame_signal(y, FRAME_LEN, HOP_LEN) * w
    P = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    return fp.dct(np.log(P + 1e-10), type=2, norm="ortho", axis=1)[:, :n_ceps]


def mfcc_tu_doan(x, s, e, n_mfcc=N_MFCC, window="hamming", n_mels=N_MELS, feature="mfcc"):
    """Nhận output bước A (x, đoạn [s, e]) -> B1 -> B2-B3 -> ma trận M x 13 của file."""
    seg, _, _ = doan_on_dinh(x, s, e)                                       # B1
    if feature == "cep":
        return plain_cepstrum_matrix(seg, n_mfcc, window)
    return mfcc_matrix(seg, n_mfcc, window=window, n_mels=n_mels)           # B2-B3


def vowel_mfcc_frames(path, n_mfcc=N_MFCC, window="hamming", n_mels=N_MELS, seg_feature="ste",
                      feature="mfcc"):
    """Đi trọn A -> B3 cho 1 file (bt2_compare.py dùng để đổi từng bước)."""
    x, sr = load_wav(path)
    s, e = segment_speech(x, sr, feature=seg_feature)
    return mfcc_tu_doan(x, s, e, n_mfcc, window, n_mels, feature)


def cac_buoc_mfcc_1_khung(seg):
    """
    Tính lại từng bước B2-B3 trên khung đầu tiên của vùng ổn định để vẽ (vehinh.ve_B2_fft, ve_B3_mfcc).
    librosa đặt cửa sổ 400 mẫu vào giữa 512 mẫu, nên khung thật là seg[56:456].
    Kết quả cc trùng với hàng đầu của mfcc_matrix(seg) (sai số ~1e-14).
    """
    off = (N_FFT - FRAME_LEN) // 2
    frame = seg[off:off + FRAME_LEN]
    w = frame * sg.get_window("hamming", FRAME_LEN)                         # B2: Hamming
    P = np.abs(np.fft.rfft(w, N_FFT)) ** 2                                  # B2: |FFT 512|^2
    mel = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS)            # B3: 40 bộ lọc Mel
    logE = librosa.power_to_db(mel @ P)                                     # B3: log (dB)
    cc_all = fp.dct(logE, type=2, norm="ortho")                             # B3: DCT
    cc = cc_all[:N_MFCC]                                                    #     giữ 13 hệ số đầu
    # Dựng ngược từ 13 hệ số (các hệ số sau = 0) -> đường bao phổ mà MFCC giữ lại
    cc13 = np.zeros_like(cc_all)
    cc13[:N_MFCC] = cc
    env = fp.idct(cc13, type=2, norm="ortho")
    f_mel = librosa.mel_frequencies(n_mels=N_MELS + 2, fmin=0, fmax=SR / 2)[1:-1]
    return dict(frame=frame, w=w, fq=np.fft.rfftfreq(N_FFT, 1 / SR), P=P, mel=mel, logE=logE, cc=cc,
                env=env, f_mel=f_mel)


def do_bien_thien_3_phan(x, s, e):
    """TB ‖MFCC(t+1) − MFCC(t)‖ trong 1/3 đầu, giữa, cuối của CẢ đoạn nguyên âm (lý do chọn B1)."""
    M = mfcc_matrix(x[s:e])
    dM = np.linalg.norm(np.diff(M, axis=0), axis=1)
    T = len(dM)
    return M, [dM[:T // 3].mean(), dM[T // 3:2 * T // 3].mean(), dM[2 * T // 3:].mean()]



# B4, B5. VECTOR MẪU

def templates_basic(train, F):
    """B4 - bước 2c + 2d: 1 vector / nguyên âm."""
    C, lab = [], []
    for v in VOWELS:
        spk_vecs = [F[p].mean(axis=0) for p, s, u in train if u == v]     # 2c
        C.append(np.mean(spk_vecs, axis=0))                                 # 2d
        lab.append(v)
    return np.array(C), lab


def templates_kmeans(train, F, K, seed=0):
    """B5 - nâng cao: K tâm cụm / nguyên âm."""
    C, lab = [], []
    for v in VOWELS:
        X = np.vstack([F[p] for p, s, u in train if u == v])
        km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(X)
        C.append(km.cluster_centers_)
        lab += [v] * K
    return np.vstack(C), lab



# C. SO KHỚP

def recognize(C, lab, test, F):
    rows = []
    for p, spk, v in test:
        f = F[p].mean(axis=0)
        d = np.linalg.norm(C - f, axis=1)                                   # 5K khoảng cách
        k = int(np.argmin(d))
        dv = {u: float(min(d[i] for i in range(len(lab)) if lab[i] == u)) for u in VOWELS}
        rows.append(dict(file=os.path.relpath(p, os.path.dirname(TEST_DIR)), speaker=spk, label=v,
                         pred=lab[k], result="Đúng" if lab[k] == v else "Sai",
                         **{f"dmin_{u}": round(dv[u], 3) for u in VOWELS}))
    return pd.DataFrame(rows)


def acc_of(df):
    return (df.result == "Đúng").mean() * 100



# D. ĐÁNH GIÁ

def confusion(y_true, y_pred, labels=VOWELS):
    """Ma trận nhầm lẫn: hàng = nhãn đúng, cột = nhãn dự đoán."""
    idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    return cm


def cm_markdown(cm, labels=VOWELS):
    """Bảng markdown của ma trận nhầm lẫn, đánh dấu ✅ ⚠️ ❌ giống màu trên hình."""
    info = vehinh.highlight_info(cm)
    tl = [f"/{l}/" for l in labels]
    lines = ["| Nhãn đúng \\ Dự đoán | " + " | ".join(tl) + " |", "|---|" + "---|" * len(labels)]
    for i, l in enumerate(tl):
        cells = []
        for j in range(len(labels)):
            c = str(cm[i, j])
            if i == j and i in info["best_all"]:
                c = f"**{c}** ✅"
            elif i == j and i == info["worst"]:
                c = f"**{c}** ⚠️"
            elif (i, j) == info["confused"] and info["confused_count"] > 0:
                c = f"**{c}** ❌"
            cells.append(c)
        lines.append(f"| {l} | " + " | ".join(cells) + " |")
    return "\n".join(lines), info



# Gọi vehinh.py

def minh_hoa_B1_B4(A, F, train, mau_paths):
    """Vẽ output B1, B2, B3, B4 cho 2 file mẫu (+ thống kê B1 trên 140 file train)."""
    b1, b1w, b23, b4 = [], [], [], []
    delta = np.array([do_bien_thien_3_phan(*[A[p][i] for i in (0, 2, 3)])[1] for p, _, _ in train])
    for p in mau_paths:
        x, sr, s, e = A[p]
        seg, a, b = doan_on_dinh(x, s, e)
        ten = ten_mau(p)
        b1.append(dict(ten=ten, sr=sr, x=x, s=s, e=e, a=a, b=b, M=len(F[p])))
        b1w.append(dict(ten=ten, Mfull=do_bien_thien_3_phan(x, s, e)[0]))
        k = cac_buoc_mfcc_1_khung(seg)
        assert np.allclose(k["cc"], F[p][0]), "minh hoạ B3 phải trùng librosa"
        b23.append(dict(ten=ten, M=F[p], **k))
        b4.append(dict(ten=ten, M=F[p], mean=F[p].mean(axis=0)))
    print(f"[B1] biến thiên MFCC TB 1/3 đầu, giữa, cuối ({len(train)} file train): "
          + ", ".join(f"{v:.2f}" for v in delta.mean(axis=0)))
    vehinh.ve_B1_vung_on_dinh(b1, _png("B1_vung_on_dinh.png"))
    vehinh.ve_B1_vi_sao_1_3_giua(b1w, delta.mean(axis=0), len(train), _png("B1_vi_sao_1_3_giua.png"))
    vehinh.ve_B2_fft(b23, _png("B2_hamming_fft.png"))
    vehinh.ve_B3_mfcc(b23, _png("B3_mfcc.png"))
    vehinh.ve_B3_mfcc_1_khung(b23[0], _png("B3_mfcc_1_khung.png"), b23[0]["ten"])
    vehinh.ve_B3_duong_bao(b23, _png("B3_duong_bao.png"))
    vehinh.ve_B4_trung_binh(b4, _png("B4_trung_binh_khung.png"))


def minh_hoa_B5(train, F, K):
    frames = {v: np.vstack([F[p] for p, _, u in train if u == v]) for v in VOWELS}
    Cb, _ = templates_basic(train, F)
    Ck, labk = templates_kmeans(train, F, K, 0)
    means = {v: Cb[i] for i, v in enumerate(VOWELS)}
    centers = {v: Ck[[j for j, u in enumerate(labk) if u == v]] for v in VOWELS}
    vehinh.ve_kmeans_pca(frames, means, centers, K, _png("B5_kmeans_pca.png"))


def minh_hoa_C(C, lab, df, F, K):
    """Lấy 1 file test ĐÚNG và 1 file test SAI đầu tiên, vẽ khoảng cách tới các mẫu."""
    mau = []
    for kq in ("Đúng", "Sai"):
        r = df[df.result == kq]
        if r.empty:
            continue
        r = r.iloc[0]
        p = os.path.join(os.path.dirname(TEST_DIR), r.file)
        f = F[p].mean(axis=0)
        d = np.linalg.norm(C - f, axis=1)
        near = {v: C[min((i for i in range(len(lab)) if lab[i] == v), key=lambda i: d[i])] for v in VOWELS}
        mau.append(dict(ten=ten_mau(p), label=r.label, pred=r.pred, f=f, near=near, d=d, lab=lab))
    vehinh.ve_C_so_khop(mau, K, _png("C_so_khop.png"))


# ============================================================================
# MAIN
# ============================================================================
def main():
    train, test = list_vowel_files(TRAIN_DIR), list_vowel_files(TEST_DIR)
    # MAU dùng dấu /; chuẩn hóa để trùng khóa đường dẫn trong A và F trên Windows.
    mau_paths = [os.path.normpath(os.path.join(DATA_DIR, m)) for m in MAU]

    # ---- A: tiền xử lý 210 file (vẽ A1..A5 cho 2 mẫu) ----
    A = chay_buoc_A(train + test)

    # ---- B1-B3: MFCC vùng ổn định của 210 file ----
    F = {p: mfcc_tu_doan(x, s, e) for p, (x, sr, s, e) in A.items()}
    n_frames = [F[p].shape[0] for p, _, _ in train]
    print(f"[Bước B] số khung ổn định/file train: min {min(n_frames)}, TB {np.mean(n_frames):.1f}, "
          f"max {max(n_frames)}")
    minh_hoa_B1_B4(A, F, train, mau_paths)

    # CV 4-fold theo người nói trên tập train (để tham khảo, không dùng tập test)
    speakers = sorted(set(s for _, s, _ in train))
    folds = [speakers[i::4] for i in range(4)]

    def cv_acc(make):
        accs = []
        for fs in folds:
            tr = [t for t in train if t[1] not in fs]
            va = [t for t in train if t[1] in fs]
            C, lab = make(tr)
            accs.append(acc_of(recognize(C, lab, va, F)))
        return np.mean(accs)

    # ---- B4 + C: bản cơ bản (K = 1) ----
    rows, runs = [], {}
    C, lab = templates_basic(train, F)
    df = recognize(C, lab, test, F)
    runs[1] = (C, lab, df)
    rows.append(dict(method="Cơ bản (TB 28 người, 1 vector/nguyên âm)", K=1,
                     cv_train=round(cv_acc(lambda tr: templates_basic(tr, F)), 2),
                     test_seed0=round(acc_of(df), 2), test_mean=round(acc_of(df), 2), test_std=0.0))
    vehinh.ve_vector_mau(C, lab, _png("B4_vector_mau_K1.png"),
                         f"B4 · 5 vector đặc trưng MFCC (cơ bản, K = 1) - test {acc_of(df):.2f}%")
    df.to_csv(_png("predictions_K1.csv"), index=False, encoding="utf-8-sig")

    # ---- B5 + C: K-means K = 2..9 ----
    for K in KS:
        accs = []
        for seed in SEEDS:
            Ck, labk = templates_kmeans(train, F, K, seed)
            dfk = recognize(Ck, labk, test, F)
            accs.append(acc_of(dfk))
            if seed == 0:
                runs[K] = (Ck, labk, dfk)
                dfk.to_csv(_png(f"predictions_K{K}.csv"), index=False, encoding="utf-8-sig")
                vehinh.ve_vector_mau(Ck, labk, _png(f"B5_vector_mau_K{K}.png"),
                                     f"B5 · 5 x {K} vector MFCC (K-means, K = {K}) - test {accs[0]:.2f}%")
        rows.append(dict(method="K-means", K=K,
                         cv_train=round(cv_acc(lambda tr: templates_kmeans(tr, F, K, 0)), 2),
                         test_seed0=round(accs[0], 2), test_mean=round(np.mean(accs), 2),
                         test_std=round(np.std(accs), 2)))
        print(f"K={K}: test(seed0) = {accs[0]:.2f}%, 5 seeds = {np.mean(accs):.2f} ± {np.std(accs):.2f}")

    # ---- D: đánh giá ----
    sm = pd.DataFrame(rows)
    sm.to_csv(_png("accuracy_by_K.csv"), index=False)
    km_rows = sm[(sm.method == "K-means") & (sm.K.isin(KS_DE))]
    bestK = int(km_rows.loc[km_rows.test_seed0.idxmax(), "K"])       # theo đề: tốt nhất trong K = 2..5
    all_rows = sm[sm.method == "K-means"]
    bestK_all = int(all_rows.loc[all_rows.test_seed0.idxmax(), "K"])  # tốt nhất trong K = 2..9 (tham khảo)
    Cb, labb, dfb = runs[bestK]

    minh_hoa_B5(train, F, bestK)
    minh_hoa_C(Cb, labb, dfb, F, bestK)
    vehinh.ve_do_chinh_xac_theo_K(sm, _png("D_do_chinh_xac_theo_K.png"))
    cm = confusion(dfb.label, dfb.pred)
    vehinh.ve_ma_tran_nham_lan(cm, VOWELS, _png(f"D_ma_tran_nham_lan_K{bestK}.png"),
                               f"D · Ma trận nhầm lẫn MFCC + K-means, K = {bestK} (tốt nhất)")
    md, info = cm_markdown(cm)
    md_all = ""
    if bestK_all != bestK:                                            # K tốt nhất khi mở rộng tới 9 (tham khảo)
        dfa = runs[bestK_all][2]
        cma = confusion(dfa.label, dfa.pred)
        vehinh.ve_ma_tran_nham_lan(cma, VOWELS, _png(f"D_ma_tran_nham_lan_K{bestK_all}_thamkhao.png"),
                                   f"D · K = {bestK_all} (tham khảo, ngoài phạm vi K = 2..5 của đề)")
        r = sm[sm.K == bestK_all].iloc[0]
        rb = sm[sm.K == bestK].iloc[0]
        md_all = (f"\n## Tham khảo: K = {bestK_all} ({acc_of(dfa):.2f}%, ngoài phạm vi đề)\n\n"
                  + cm_markdown(cma)[0] + "\n\n"
                  + f"- 5 seed: K = {bestK_all}: {r.test_mean:.2f} ± {r.test_std:.2f}  |  "
                    f"K = {bestK}: {rb.test_mean:.2f} ± {rb.test_std:.2f}\n"
                  + f"- CV train: K = {bestK_all}: {r.cv_train:.2f}  |  K = {bestK}: {rb.cv_train:.2f}\n"
                  + "- File sai: " + ", ".join(f"{f} → /{p_}/" for f, p_ in
                                               dfa[dfa.result == "Sai"][["file", "pred"]].values) + "\n")
    cm0 = confusion(runs[1][2].label, runs[1][2].pred)
    vehinh.ve_ma_tran_nham_lan(cm0, VOWELS, _png("D_ma_tran_nham_lan_K1.png"),
                               "D · Ma trận nhầm lẫn MFCC cơ bản (K = 1)")

    with open(_png("summary.md"), "w", encoding="utf-8") as f:
        f.write("# BT2 - Nhận dạng nguyên âm dùng MFCC (N_MFCC = 13) + K-means\n\n")
        f.write("- MFCC: librosa, khung 25 ms, dịch 10 ms, Hamming, n_fft 512, 40 bộ lọc Mel, 13 hệ số c0..c12\n")
        f.write("- K-means: sklearn KMeans (n_init = 10) trên tất cả khung ổn định của 28 người / nguyên âm\n")
        f.write("- test_seed0: kết quả chính (random_state = 0); test_mean ± std: 5 seed khác nhau\n\n")
        f.write("## Độ chính xác theo K (%)\n\n" + sm.to_markdown(index=False) + "\n\n")
        f.write(f"- Theo đề (K = 2..5): K tốt nhất = {bestK}. Trong K = 2..9: K tốt nhất = {bestK_all} "
                "(hoà thì lấy K nhỏ hơn). Đồ thị: D_do_chinh_xac_theo_K.png\n\n")
        f.write(f"## Ma trận nhầm lẫn - K = {bestK} ({acc_of(dfb):.2f}%)\n\n{md}\n\n")
        f.write("- ✅ Nhận dạng đúng nhiều nhất: " + ", ".join(f"/{VOWELS[k]}/" for k in info["best_all"])
                + f" ({info['best_rate'] * 100:.1f}%)\n")
        f.write(f"- ⚠️ Nhận dạng đúng ít nhất: /{VOWELS[info['worst']]}/ ({info['worst_rate'] * 100:.1f}%)\n")
        i, j = info["confused"]
        f.write(f"- ❌ Nhầm nhiều nhất: /{VOWELS[i]}/ → /{VOWELS[j]}/ ({info['confused_count']} lần)\n")
        f.write("\n## File test nhận sai\n\n" + dfb[dfb.result == "Sai"][["file", "label", "pred"]]
                .to_markdown(index=False) + "\n" + md_all)
    print("\n" + sm.to_string(index=False))
    print(f"\nBest K = {bestK}\n{cm}")


if __name__ == "__main__":
    main()
