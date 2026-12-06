
import numpy as np
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

VOWELS = ["a", "e", "i", "o", "u"]
COLORS = ["#e63946", "#f4a261", "#2a9d8f", "#457b9d", "#6a4c93"]
CAM, XANH, XAM, DO = "#f4a261", "#2a9d8f", "#555555", "#d00000"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def _save(fig, out_png, title):
    fig.suptitle(title, fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def _grid(nrows, ncols, w=6.2, h=2.9):
    fig, ax = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows + 0.5), squeeze=False)
    return fig, ax


# ============================================================================
# BƯỚC A. TIỀN XỬ LÝ  (mỗi hình: 1 cột / mẫu)
# ============================================================================
def ve_A1_waveform(mau, out_png):
    """mau[i]: ten, sr, raw (sóng đọc thẳng từ file), x (sau khi bỏ DC + chuẩn hoá)."""
    fig, ax = _grid(2, len(mau), h=2.4)
    for c, m in enumerate(mau):
        t = np.arange(len(m["x"])) / m["sr"]
        ax[0, c].plot(t, m["raw"], lw=.5, color="#4a6fa5")
        ax[0, c].set_title(f"{m['ten']}: {len(m['raw'])} mẫu, {m['sr']} Hz, {len(m['raw']) / m['sr']:.2f} s\n"
                           f"waveform gốc: max|x| = {np.max(np.abs(m['raw'])):.3f}, DC = {np.mean(m['raw']):+.5f}")
        ax[0, c].set_ylabel("Biên độ")
        ax[1, c].plot(t, m["x"], lw=.5, color=XAM)
        ax[1, c].set_ylim(-1.05, 1.05)
        ax[1, c].set_title("sau A1: bỏ DC, chia cho max|x| → biên độ [−1, 1]")
        ax[1, c].set_xlabel("Thời gian (s)")
        ax[1, c].set_ylabel("Biên độ")
    _save(fig, out_png, "A1 · Đọc file .wav → waveform, rồi chuẩn hoá để mọi file cùng thang biên độ")


def ve_A2_chia_khung(mau, out_png):
    """mau[i]: ten, sr, x, s (mẫu bắt đầu nguyên âm), fl, hop, n_khung."""
    fig, ax = _grid(1, len(mau), h=3)
    for c, m in enumerate(mau):
        sr, fl, hop = m["sr"], m["fl"], m["hop"]
        k0 = m["s"] // hop
        t = np.arange(len(m["x"])) / sr
        ax[0, c].plot(t, m["x"], lw=.6, color=XAM)
        for k in range(k0, k0 + 6):
            ax[0, c].axvspan(k * hop / sr, (k * hop + fl) / sr, color=COLORS[k % 5], alpha=.15)
            ax[0, c].annotate(f"khung {k}", ((k * hop + fl / 2) / sr, 0.95 - 0.06 * (k - k0)),
                              xycoords=("data", "axes fraction"), fontsize=7, ha="center", color=COLORS[k % 5])
        ax[0, c].set_xlim(k0 * hop / sr - 0.01, (k0 * hop + 5 * hop + fl) / sr + 0.01)
        ax[0, c].set_title(f"{m['ten']}: {m['n_khung']} khung × {fl} mẫu, dịch {hop} mẫu")
        ax[0, c].set_xlabel("Thời gian (s) - phóng to quanh đầu nguyên âm")
    _save(fig, out_png, "A2 · Chia khung 25 ms (400 mẫu), dịch 10 ms (160 mẫu): khung sau chồng 60% lên khung trước")


def ve_A3_ste(mau, out_png):
    """mau[i]: ten, sr, x, log_ste, hop, fl."""
    fig, ax = _grid(2, len(mau), h=2.3)
    for c, m in enumerate(mau):
        sr = m["sr"]
        t = np.arange(len(m["x"])) / sr
        tf = (np.arange(len(m["log_ste"])) * m["hop"] + m["fl"] / 2) / sr
        ax[0, c].plot(t, m["x"], lw=.5, color=XAM)
        ax[0, c].set_title(m["ten"])
        ax[1, c].plot(tf, m["log_ste"], color="#264653")
        ax[1, c].set_ylabel("10·log10 Σx² (dB)")
        ax[1, c].set_xlabel("Thời gian (s)")
        ax[1, c].set_title(f"STE: 1 số / khung, từ {m['log_ste'].min():.0f} đến {m['log_ste'].max():.0f} dB")
    _save(fig, out_png, "A3 · Năng lượng ngắn hạn STE (dB): nguyên âm nổi hẳn lên trên nền lặng")


def ve_A4_otsu(mau, out_png):
    """mau[i]: ten, log_ste, thr."""
    fig, ax = _grid(1, len(mau), h=3.2)
    for c, m in enumerate(mau):
        ls, thr = m["log_ste"], m["thr"]
        a = ax[0, c]
        n, bins, patches = a.hist(ls, bins=40, color="#457b9d")
        for p, b0 in zip(patches, bins[:-1]):
            if b0 >= thr:
                p.set_facecolor(CAM)
        a.axvline(thr, color="r", ls="--", lw=2)
        a.text(thr + .5, max(n) * .85, f"T = {thr:.1f} dB", color="r")
        a.set_title(f"{m['ten']}: {np.sum(ls <= thr)} khung lặng | {np.sum(ls > thr)} khung tiếng nói")
        a.set_xlabel("log-STE (dB)")
        a.set_ylabel("Số khung")
    _save(fig, out_png, "A4 · Ngưỡng Otsu: chọn T để 2 nhóm (lặng | tiếng nói) tách nhau nhất, mỗi file 1 ngưỡng riêng")


def ve_A5_doan(mau, out_png):
    """mau[i]: ten, sr, x, hop, fl, mask_otsu, mask, s, e."""
    from itertools import groupby
    fig, ax = _grid(2, len(mau), h=2.3)
    for c, m in enumerate(mau):
        sr, hop, fl = m["sr"], m["hop"], m["fl"]
        tf = (np.arange(len(m["mask"])) * hop + fl / 2) / sr
        n_otsu = sum(k for k, _ in groupby(m["mask_otsu"]))
        ax[0, c].fill_between(tf, 1.6, 1.6 + m["mask_otsu"], step="mid", color="#999", alpha=.7)
        ax[0, c].fill_between(tf, 0, m["mask"], step="mid", color=CAM, alpha=.8)
        ax[0, c].set_yticks([0.5, 2.1], ["sau hậu xử lý", "sau Otsu"])
        ax[0, c].set_ylim(-0.1, 2.7)
        ax[0, c].set_title(f"{m['ten']}: Otsu {n_otsu} đoạn → hậu xử lý còn 1 đoạn")
        t = np.arange(len(m["x"])) / sr
        ax[1, c].plot(t, m["x"], lw=.5, color=XAM)
        ax[1, c].axvspan(m["s"] / sr, m["e"] / sr, color=CAM, alpha=.35)
        ax[1, c].set_title(f"Output bước A: nguyên âm [{m['s'] / sr:.2f}, {m['e'] / sr:.2f}] s "
                           f"({(m['e'] - m['s']) / sr * 1000:.0f} ms) = đoạn dài nhất")
        ax[1, c].set_xlabel("Thời gian (s)")
    _save(fig, out_png, "A5 · Gộp khoảng lặng < 300 ms, bỏ tiếng < 60 ms, chọn đoạn dài nhất")


def ve_A_tong_hop(m, out_png):
    """1 file, 4 ô: chia khung, STE, histogram + Otsu, kết quả (hình 'phân đoạn' trên slide).
    m: ten, sr, x, s, e, log_ste, thr, hop, fl."""
    x, sr, s, e = m["x"], m["sr"], m["s"], m["e"]
    ls, thr, hop, fl = m["log_ste"], m["thr"], m["hop"], m["fl"]
    t = np.arange(len(x)) / sr
    tf = (np.arange(len(ls)) * hop + fl / 2) / sr
    fig, ax = plt.subplots(2, 2, figsize=(12, 6.4))
    k0 = s // hop
    ax[0, 0].plot(t, x, lw=.6, color=XAM)
    for k in range(k0, k0 + 8):
        ax[0, 0].axvspan(k * hop / sr, (k * hop + fl) / sr, color=COLORS[k % 5], alpha=.15)
    ax[0, 0].set_xlim(k0 * hop / sr - 0.02, (k0 + 12) * hop / sr)
    ax[0, 0].set_title(f"① Chia khung {fl} mẫu, dịch {hop} mẫu: các khung chồng nhau")
    ax[0, 0].set_xlabel("Thời gian (s) - phóng to")
    ax[0, 1].plot(tf, ls, color="#264653")
    ax[0, 1].axhline(thr, color="r", ls="--", label=f"ngưỡng {thr:.1f} dB")
    ax[0, 1].fill_between(tf, ls.min(), ls, where=ls > thr, color=CAM, alpha=.4, label="khung > ngưỡng")
    ax[0, 1].set_title("② STE = Σ x² mỗi khung, đổi sang dB")
    ax[0, 1].set_xlabel("Thời gian (s)")
    ax[0, 1].legend(fontsize=8)
    ax[1, 0].hist(ls, bins=40, color="#457b9d")
    ax[1, 0].axvline(thr, color="r", ls="--", lw=2)
    ax[1, 0].text(thr + .5, ax[1, 0].get_ylim()[1] * .85, f"Ngưỡng Otsu\n{thr:.1f} dB", color="r")
    ax[1, 0].set_title('③ Histogram log-STE: 2 "đồi" = khoảng lặng | tiếng nói')
    ax[1, 0].set_xlabel("log-STE (dB)")
    ax[1, 0].set_ylabel("Số khung")
    ax[1, 1].plot(t, x, lw=.5, color=XAM)
    ax[1, 1].axvspan(s / sr, e / sr, color=CAM, alpha=.35, label="Nguyên âm (đoạn dài nhất)")
    ax[1, 1].set_title(f"④ Output bước A: nguyên âm {s / sr:.2f}–{e / sr:.2f} s")
    ax[1, 1].set_xlabel("Thời gian (s)")
    ax[1, 1].legend(fontsize=8, loc="lower right")
    _save(fig, out_png, f"Bước A · Phân đoạn {m['ten']} qua 4 bước")


# ============================================================================
# BƯỚC B. TRÍCH ĐẶC TRƯNG + VECTOR MẪU
# ============================================================================
def ve_B1_vung_on_dinh(mau, out_png):
    """mau[i]: ten, sr, x, s, e, a, b."""
    fig, ax = _grid(1, len(mau), h=3)
    for c, m in enumerate(mau):
        sr = m["sr"]
        t = np.arange(len(m["x"])) / sr
        a_ = ax[0, c]
        a_.plot(t, m["x"], lw=.5, color=XAM)
        a_.axvspan(m["s"] / sr, m["e"] / sr, color=CAM, alpha=.3, label="nguyên âm (từ bước A)")
        a_.axvspan(m["a"] / sr, m["b"] / sr, color=XANH, alpha=.45, label="1/3 giữa = vùng ổn định")
        a_.set_xlim(m["s"] / sr - 0.08, m["e"] / sr + 0.08)
        a_.set_title(f"{m['ten']}: vùng ổn định {m['a'] / sr:.2f}–{m['b'] / sr:.2f} s → {m['M']} khung MFCC")
        a_.set_xlabel("Thời gian (s)")
        a_.legend(fontsize=7, loc="lower right")
    _save(fig, out_png, "B1 · Bỏ 1/3 đầu (chuyển tiếp) và 1/3 cuối (tắt dần), giữ 1/3 giữa phổ ổn định")


def ve_B1_vi_sao_1_3_giua(mau, delta3, n_file, out_png):
    """
    mau[i]: ten, Mfull (MFCC mọi khung của CẢ đoạn nguyên âm, T x 13)
    delta3: [TB ‖MFCC(t+1) − MFCC(t)‖ của 1/3 đầu, giữa, cuối] trên n_file file train
    """
    fig, ax = plt.subplots(1, len(mau) + 1, figsize=(6 * len(mau) + 4.5, 3.6),
                           gridspec_kw={"width_ratios": [2.2] * len(mau) + [1]})
    for c, m in enumerate(mau):
        M = m["Mfull"]
        T = len(M)
        for k, col in [(1, "#457b9d"), (2, COLORS[0]), (3, XANH)]:
            ax[c].plot(M[:, k], color=col, label=f"c{k}")
        y1 = ax[c].get_ylim()[1]
        for j, (n, col) in enumerate([("1/3 đầu", "#fde2e4"), ("1/3 giữa (lấy)", "#d8f3dc"), ("1/3 cuối", "#fde2e4")]):
            ax[c].axvspan(j * T / 3, (j + 1) * T / 3, color=col, alpha=.7, zorder=0)
            ax[c].text((j + .5) * T / 3, y1 * .92, n, ha="center", fontsize=8)
        ax[c].set_title(f"{m['ten']}: c1..c3 theo thời gian trên cả đoạn nguyên âm")
        ax[c].set_xlabel("Khung (10 ms)")
        ax[c].legend(fontsize=7, loc="lower right")
    a_ = ax[-1]
    a_.bar(["1/3 đầu", "1/3 giữa", "1/3 cuối"], delta3, color=["#e9a3a9", "#52b788", "#e9a3a9"])
    for i, v in enumerate(delta3):
        a_.text(i, v + .2, f"{v:.2f}", ha="center")
    a_.set_title(f"‖MFCC(t+1) − MFCC(t)‖ trung bình\n{n_file} file train (thấp = ổn định)", fontsize=9)
    _save(fig, out_png, "B1 · Vì sao lấy 1/3 giữa: MFCC ở đoạn giữa thay đổi chậm nhất")


def ve_B2_fft(mau, out_png):
    """mau[i]: ten, frame (400 mẫu), w (frame × Hamming), fq, P (|FFT|^2)."""
    fig, ax = _grid(len(mau), 2, h=2.6)
    for r, m in enumerate(mau):
        ax[r, 0].plot(m["frame"], color="#999", label="khung gốc")
        ax[r, 0].plot(m["w"], color=COLORS[0], label="× Hamming")
        ax[r, 0].set_title(f"{m['ten']}: khung đầu vùng ổn định, 400 mẫu × Hamming")
        ax[r, 0].legend(fontsize=7)
        ax[r, 1].plot(m["fq"], 10 * np.log10(m["P"] + 1e-10), color="#457b9d")
        ax[r, 1].set_title(f"|FFT 512|² → {len(m['P'])} điểm phổ công suất (dB)")
    ax[-1, 0].set_xlabel("mẫu")
    ax[-1, 1].set_xlabel("Hz")
    _save(fig, out_png, "B2 · Cửa sổ Hamming + FFT 512 điểm: Hamming làm 2 mép khung về 0, giảm rò phổ")


def ve_B3_mfcc(mau, out_png):
    """mau[i]: ten, fq, P, mel (40 x 257), logE (40), cc (13), M (số khung x 13)."""
    fig, ax = _grid(len(mau), 4, w=4.4, h=2.8)
    for r, m in enumerate(mau):
        PdB = 10 * np.log10(m["P"] + 1e-10)
        ax[r, 0].plot(m["fq"], PdB, color="#bbb", lw=.8)
        sc = PdB.max() - PdB.min()
        for f_ in m["mel"][::3]:
            ax[r, 0].plot(m["fq"], PdB.min() + f_ / f_.max() * sc * .5, lw=.7)
        ax[r, 0].set_title(f"{m['ten']}\n① {len(m['mel'])} bộ lọc Mel đặt lên phổ")
        ax[r, 1].bar(range(len(m["logE"])), m["logE"], color=XANH)
        ax[r, 1].set_title(f"② log năng lượng {len(m['logE'])} dải Mel")
        ax[r, 2].bar(range(len(m["cc"])), m["cc"], color=["#999"] + [COLORS[0]] * (len(m["cc"]) - 1))
        ax[r, 2].set_xticks(range(len(m["cc"])), [f"c{i}" for i in range(len(m["cc"]))], fontsize=6)
        ax[r, 2].set_title("③ DCT → 13 MFCC của khung này")
        im = ax[r, 3].imshow(m["M"].T, aspect="auto", origin="lower", cmap="coolwarm")
        ax[r, 3].set_yticks(range(0, 13, 2), [f"c{i}" for i in range(0, 13, 2)], fontsize=7)
        ax[r, 3].set_title(f"④ Output B3: ma trận {m['M'].shape[0]} khung × 13")
        fig.colorbar(im, ax=ax[r, 3], fraction=.05)
    ax[-1, 0].set_xlabel("Hz")
    ax[-1, 1].set_xlabel("chỉ số bộ lọc")
    ax[-1, 3].set_xlabel("khung")
    _save(fig, out_png, "B3 · Mel → log → DCT = MFCC 13 hệ số mỗi khung (tính đúng như librosa.feature.mfcc)")


def ve_B3_mfcc_1_khung(k, out_png, ten):
    """Hình 5 ô trên slide: Hamming → |FFT|² → 40 Mel → log → DCT, cho 1 khung. k: dict từ cac_buoc_mfcc_1_khung."""
    fig, ax = plt.subplots(1, 5, figsize=(18, 3.6))
    ax[0].plot(k["frame"], color="#999", label="khung gốc")
    ax[0].plot(k["w"], color=COLORS[0], label="× Hamming")
    ax[0].set_title(f"⓪ 1 khung {len(k['frame'])} mẫu × Hamming")
    ax[0].set_xlabel("mẫu")
    ax[0].legend(fontsize=8)
    ax[1].plot(k["fq"], 10 * np.log10(k["P"] + 1e-10), color="#457b9d")
    ax[1].set_title(f"① |FFT|² → {len(k['P'])} điểm (dB)")
    ax[1].set_xlabel("Hz")
    for f_ in k["mel"][::2]:
        ax[2].plot(k["fq"], f_ / f_.max(), lw=.8)
    ax[2].set_title(f"② {len(k['mel'])} bộ lọc tam giác thang Mel\n(dày ở tần số thấp, thưa ở cao)")
    ax[2].set_xlabel("Hz")
    ax[3].bar(range(len(k["logE"])), k["logE"], color=XANH)
    ax[3].set_title(f"③ log năng lượng {len(k['logE'])} dải Mel\n(≈ đường bao phổ)")
    ax[3].set_xlabel("chỉ số bộ lọc")
    n = len(k["cc"])
    ax[4].bar(range(n), k["cc"], color=["#999"] + [COLORS[0]] * (n - 1))
    ax[4].set_xticks(range(n), [f"c{i}" for i in range(n)], fontsize=7)
    ax[4].set_title(f"④ DCT → giữ {n} hệ số đầu = MFCC\n(c0 ~ năng lượng, c1.. ~ hình dạng phổ)")
    _save(fig, out_png, f"B2–B3 · Bên trong MFCC trên 1 khung thật: {ten}")


def ve_B3_duong_bao(mau, out_png):
    """mau[i]: ten, fq, P, f_mel (tần số tâm 40 bộ lọc), logE (dB), env (dựng lại từ 13 MFCC, dB)."""
    fig, ax = _grid(1, len(mau), h=3.8)
    for c, m in enumerate(mau):
        a_ = ax[0, c]
        a_.plot(m["fq"], 10 * np.log10(m["P"] + 1e-10), color="#bbb", lw=1, label="phổ FFT (gai = hài âm, cao độ)")
        a_.plot(m["f_mel"], m["logE"], "o", color=XANH, ms=4, label="log năng lượng 40 dải Mel")
        a_.plot(m["f_mel"], m["env"], color=COLORS[0], lw=2.5, label="dựng lại từ 13 MFCC = đường bao")
        a_.set_xlim(0, 8000)
        a_.set_xlabel("Hz")
        a_.set_ylabel("dB")
        a_.set_title(m["ten"])
        a_.legend(fontsize=7, loc="upper right")
    _save(fig, out_png, "B3 · 13 MFCC giữ đường bao phổ (formant → phân biệt nguyên âm), bỏ hài âm (cao độ người nói)")


def ve_B4_trung_binh(mau, out_png):
    """mau[i]: ten, M (số khung x 13), mean (13)."""
    fig, ax = _grid(1, len(mau), h=3.2)
    for c, m in enumerate(mau):
        x = np.arange(m["M"].shape[1])
        for row in m["M"]:
            ax[0, c].plot(x, row, color="#bbb", lw=.7)
        ax[0, c].plot(x, m["mean"], "-o", color=COLORS[0], lw=2, ms=4, label="trung bình = vector của file")
        ax[0, c].set_xticks(x, [f"c{k}" for k in x], fontsize=7)
        ax[0, c].set_title(f"{m['ten']}: {m['M'].shape[0]} khung (xám) → 1 vector 13 chiều (đỏ)")
        ax[0, c].legend(fontsize=7)
    _save(fig, out_png, "B4 · Trung bình các khung trong vùng ổn định → 1 vector MFCC / file (bước 2c)")


def ve_vector_mau(C, lab, out_png, title):
    """C: (5·K) x 13 vector mẫu, lab: nhãn tương ứng. K = 1 là bản cơ bản."""
    n = C.shape[1]
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, v in enumerate(VOWELS):
        idx = [j for j, u in enumerate(lab) if u == v]
        for m, j in enumerate(idx):
            ax.plot(x, C[j], "-o", color=COLORS[i], ms=4, lw=1.8 if m == 0 else 1.0,
                    alpha=1 if m == 0 else 0.55, label=f"/{v}/" if m == 0 else None)
    ax.set_xticks(x, [f"c{k}" for k in x])
    ax.set_xlabel("Hệ số MFCC")
    ax.set_ylabel("Giá trị")
    ax.grid(alpha=0.3)
    ax.legend(ncol=5)
    ins = ax.inset_axes([0.42, 0.08, 0.56, 0.45])       # phóng to c1..c12 (c0 lớn hơn nhiều)
    for i, v in enumerate(VOWELS):
        for j in [j for j, u in enumerate(lab) if u == v]:
            ins.plot(x[1:], C[j][1:], "-", color=COLORS[i], lw=1, alpha=0.8)
    ins.set_xticks(x[1:], [f"c{k}" for k in x[1:]], fontsize=7)
    ins.tick_params(labelsize=7)
    ins.set_title("phóng to c1..c12", fontsize=8)
    _save(fig, out_png, title)


def ve_kmeans_pca(frames, means, centers, K, out_png):
    """
    frames : dict nguyên âm -> ma trận (số khung) x 13, mọi khung ổn định của 28 người
    means  : dict nguyên âm -> vector TB (bản cơ bản);  centers: dict nguyên âm -> K x 13 tâm cụm
    PCA chỉ để chiếu 13 -> 2 chiều cho dễ nhìn; K-means và so khớp chạy trên đủ 13 chiều.
    """
    pca = PCA(2).fit(np.vstack([frames[v] for v in VOWELS]))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.4), sharex=True, sharey=True)
    for i, v in enumerate(VOWELS):
        Z = pca.transform(frames[v])
        for k in (0, 1):
            ax[k].scatter(Z[:, 0], Z[:, 1], s=6, color=COLORS[i], alpha=.25)
        zm = pca.transform(means[v][None])[0]
        ax[0].scatter(*zm, s=240, marker="*", color=COLORS[i], edgecolor="k", zorder=5, label=f"/{v}/")
        zc = pca.transform(centers[v])
        ax[1].scatter(zc[:, 0], zc[:, 1], s=120, marker="X", color=COLORS[i], edgecolor="k", zorder=5,
                      label=f"/{v}/ ({K} tâm)")
    ax[0].set_title("Cơ bản (2d): 1 vector TB / nguyên âm (★)\nmỗi chấm = 1 khung MFCC (PCA 13 → 2 chiều)")
    ax[1].set_title(f"K-means K = {K}: {K} tâm cụm / nguyên âm (✕)\nphủ được nhiều kiểu giọng hơn")
    for a_ in ax:
        a_.legend(fontsize=8)
        a_.set_xlabel("PC1")
    ax[0].set_ylabel("PC2")
    _save(fig, out_png, "B5 · K-means trên mọi khung ổn định của 28 người")


# ============================================================================
# BƯỚC C. SO KHỚP
# ============================================================================
def ve_C_so_khop(mau, K, out_png):
    """mau[i]: ten, label, pred, f (13), d (khoảng cách tới 5K mẫu), lab (nhãn 5K mẫu),
               near (dict nguyên âm -> vector mẫu gần nhất của nguyên âm đó)."""
    fig, ax = plt.subplots(len(mau), 2, figsize=(14, 3.1 * len(mau) + .5), squeeze=False,
                           gridspec_kw={"width_ratios": [1, 1.4]})
    for r, m in enumerate(mau):
        x = np.arange(len(m["f"]))
        ax[r, 0].plot(x, m["f"], "-o", color="k", lw=2, ms=4, label="vector file test")
        for v in sorted({m["label"], m["pred"]}):
            ax[r, 0].plot(x, m["near"][v], "--", color=COLORS[VOWELS.index(v)], lw=1.5, label=f"mẫu /{v}/ gần nhất")
        ax[r, 0].set_xticks(x, [f"c{k}" for k in x], fontsize=7)
        ax[r, 0].legend(fontsize=7)
        kq = "ĐÚNG" if m["label"] == m["pred"] else "SAI"
        ax[r, 0].set_title(f"{m['ten']} (nhãn /{m['label']}/) → /{m['pred']}/: {kq}")
        d, lab = np.asarray(m["d"]), m["lab"]
        k = int(np.argmin(d))
        idx = {}
        names = []
        for l in lab:
            idx[l] = idx.get(l, 0) + 1
            names.append(f"{l}{idx[l]}")
        ax[r, 1].bar(range(len(d)), d, color=[COLORS[VOWELS.index(l)] for l in lab])
        ax[r, 1].bar([k], [d[k]], color="none", edgecolor="k", lw=2.5)
        ax[r, 1].set_xticks(range(len(d)), names, fontsize=7)
        ax[r, 1].set_ylim(d.min() * .8, d.max() * 1.05)
        d_true = min(d[i] for i in range(len(d)) if lab[i] == m["label"])
        ax[r, 1].set_title(f"Euclidean tới {len(d)} vector mẫu: gần nhất {names[k]} = {d[k]:.2f}"
                           + ("" if kq == "ĐÚNG" else f"  (gần nhất của /{m['label']}/ = {d_true:.2f})"))
    _save(fig, out_png, f"C · So khớp với 5 × {K} vector mẫu: 1 file ĐÚNG và 1 file SAI")


# ============================================================================
# BƯỚC D. ĐÁNH GIÁ
# ============================================================================
def ve_do_chinh_xac_theo_K(sm, out_png):
    """sm: bảng có cột K, cv_train, test_seed0, test_mean, test_std (K = 1 là bản cơ bản)."""
    d = sm.sort_values("K")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.fill_between(d.K, d.test_mean - d.test_std, d.test_mean + d.test_std, color=CAM, alpha=.25,
                    label="Test: TB ± std 5 seed")
    ax.plot(d.K, d.test_seed0, "-o", color="#B85C12", label="Test (seed 0)")
    ax.plot(d.K, d.cv_train, "--s", color="#1B7A70", label="CV 4-fold trên train")
    ax.axvspan(1.5, 5.5, color="#eeeeee", zorder=0)
    ax.text(3.5, ax.get_ylim()[0] + 0.5, "K theo đề", ha="center", color="#666")
    for k, v in zip(d.K, d.test_seed0):
        ax.text(k, v + 0.4, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_xticks(d.K, ["1\n(cơ bản)"] + [str(k) for k in d.K[1:]])
    ax.set_xlabel("K (số vector mẫu / nguyên âm)")
    ax.set_ylabel("Độ chính xác (%)")
    ax.grid(alpha=.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9)
    _save(fig, out_png, "D · Độ chính xác theo K")


def highlight_info(cm):
    """Ô cần tô: nguyên âm đúng nhiều nhất, đúng ít nhất, cặp nhầm nhiều nhất."""
    rec = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    best = int(np.argmax(rec))
    off = cm.copy()
    np.fill_diagonal(off, -1)
    i, j = np.unravel_index(np.argmax(off), off.shape)
    worst = int(np.argmin(rec))
    best_all = [int(k) for k in np.where(np.isclose(rec, rec[best]))[0]]
    return dict(best=best, best_all=best_all, best_rate=rec[best], worst=worst, worst_rate=rec[worst],
                confused=(int(i), int(j)), confused_count=int(off[i, j]))


def ve_ma_tran_nham_lan(cm, labels, out_png, title):
    info = highlight_info(cm)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(6, 5.4))
    ax.imshow(cm, cmap="Blues")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    for b in info["best_all"]:
        ax.add_patch(Rectangle((b - .5, b - .5), 1, 1, fill=False, ec=XANH, lw=3))
    w = info["worst"]
    ax.add_patch(Rectangle((w - .5, w - .5), 1, 1, fill=False, ec="#e76f51", lw=3))
    if info["confused_count"] > 0:
        i, j = info["confused"]
        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=DO, lw=3, ls="--"))
    tl = [f"/{l}/" for l in labels]
    ax.set_xticks(range(n), tl)
    ax.set_yticks(range(n), tl)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn đúng")
    acc = np.trace(cm) / cm.sum() * 100
    ax.set_title(f"Độ chính xác = {acc:.2f}%  |  xanh: đúng nhiều nhất, cam: đúng ít nhất,"
                 f"\nđỏ nét đứt: cặp nhầm nhiều nhất", fontsize=9)
    _save(fig, out_png, title)
    return info


# ============================================================================
# ĐỐI CHIẾU PHƯƠNG PHÁP (bt2_compare.py)
# ============================================================================
def ve_ss_ste_ma_zcr(mau, out_png):
    """mau[i]: ten, sr, hop, fl, ste/ma: dict(ls, thr, s, e), zcr (tỉ lệ đổi dấu mỗi khung), s, e (theo STE)."""
    fig, ax = _grid(3, len(mau), h=2.2)
    for c, m in enumerate(mau):
        tf = (np.arange(len(m["zcr"])) * m["hop"] + m["fl"] / 2) / m["sr"]
        for r, (k, ten, col) in enumerate([("ste", "STE = Σx² (nhóm chọn)", "#264653"), ("ma", "MA = Σ|x|", "#8d6e63")]):
            d = m[k]
            ax[r, c].plot(tf, d["ls"], color=col)
            ax[r, c].axhline(d["thr"], color="r", ls="--", lw=1)
            ax[r, c].axvspan(d["s"] / m["sr"], d["e"] / m["sr"], color=CAM, alpha=.3)
            ins = (tf * m["sr"] >= d["s"]) & (tf * m["sr"] <= d["e"])
            gap = np.median(d["ls"][ins]) - np.median(d["ls"][~ins])
            ax[r, c].set_title(f"{m['ten']} · {ten}: chênh tiếng nói − lặng ≈ {gap:.0f} dB, "
                               f"đoạn {d['s'] / m['sr']:.2f}–{d['e'] / m['sr']:.2f} s", fontsize=8)
        ax[2, c].plot(tf, m["zcr"], color="#6a4c93")
        ax[2, c].axvspan(m["ste"]["s"] / m["sr"], m["ste"]["e"] / m["sr"], color=CAM, alpha=.3)
        ax[2, c].set_title("ZCR (tỉ lệ đổi dấu): trong và ngoài nguyên âm không tách bạch → không dùng một mình", fontsize=8)
        ax[2, c].set_xlabel("Thời gian (s)")
    _save(fig, out_png, "Đối chiếu A3 · STE, MA, ZCR: STE bình phương nên tiếng nói tách khỏi lặng rõ nhất")


def ve_ss_nguong(mau, out_png):
    """mau[i]: ten, sr, hop, fl, ls (log-STE), nguong (dict tên -> ngưỡng dB)."""
    fig, ax = _grid(1, len(mau), h=3.6)
    cols = [XANH, "#e76f51", "#6a4c93"]
    for c, m in enumerate(mau):
        tf = (np.arange(len(m["ls"])) * m["hop"] + m["fl"] / 2) / m["sr"]
        ax[0, c].plot(tf, m["ls"], color="#264653")
        for (n, th), col in zip(m["nguong"].items(), cols):
            ax[0, c].axhline(th, color=col, ls="--", lw=2, label=f"{n}: {th:.1f} dB")
        ax[0, c].set_title(m["ten"])
        ax[0, c].set_xlabel("Thời gian (s)")
        ax[0, c].set_ylabel("log-STE (dB)")
        ax[0, c].legend(fontsize=7, loc="upper right")
    _save(fig, out_png, "Đối chiếu A4 · 3 cách đặt ngưỡng: Otsu tự thích nghi theo từng file")


def ve_ss_cua_so(mau, out_png):
    """mau[i]: ten, fq, spectra (dict tên cửa sổ -> |FFT|^2 dB)."""
    fig, ax = _grid(1, len(mau), h=3.4)
    cols = {"Hamming (nhóm)": COLORS[0], "Chữ nhật": "#999", "Hann": XANH}
    for c, m in enumerate(mau):
        for k, S in m["spectra"].items():
            ax[0, c].plot(m["fq"], S, lw=1.1 if k.startswith("Hamming") else .8, color=cols[k], label=k)
        ax[0, c].set_xlim(0, 4000)
        ax[0, c].set_title(f"{m['ten']}: phổ cùng 1 khung với 3 cửa sổ")
        ax[0, c].set_xlabel("Hz")
        ax[0, c].set_ylabel("dB")
        ax[0, c].legend(fontsize=7)
    _save(fig, out_png, "Đối chiếu B2 · Cửa sổ: chữ nhật rò phổ (giữa các hài bị lấp), Hamming/Hann gần như nhau")


def ve_ss_mel(mau, out_png):
    """mau[i]: ten, vecs (dict tên phương án -> vector 13 của file, c0..c12)."""
    fig, ax = _grid(1, len(mau), h=3.4)
    for c, m in enumerate(mau):
        for (k, v), col in zip(m["vecs"].items(), [COLORS[0], CAM, COLORS[3], "#999"]):
            ax[0, c].plot(range(1, 13), v[1:], "-o", ms=3, color=col, lw=1.5 if "40" in k else 1, label=k)
        ax[0, c].set_xticks(range(1, 13), [f"c{i}" for i in range(1, 13)], fontsize=7)
        ax[0, c].set_title(f"{m['ten']}: vector c1..c12 của file theo từng phương án")
        ax[0, c].legend(fontsize=7)
    _save(fig, out_png, "Đối chiếu B3 · Số bộ lọc Mel: 26/40/64 cho vector gần nhau, bỏ Mel thì khác hẳn")


def ve_doi_chieu(df, out_png):
    """df: bảng có cột phuong_an, cv_K1, cv_K4; dòng 0 là cấu hình nhóm."""
    base = df.iloc[0]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    y = np.arange(len(df))
    ax.barh(y - 0.2, df.cv_K1, height=0.38, color="#1B7A70", label="CV K = 1")
    ax.barh(y + 0.2, df.cv_K4, height=0.38, color="#B85C12", label="CV K = 4")
    for i, (a, b) in enumerate(zip(df.cv_K1, df.cv_K4)):
        ax.text(a + 0.3, i - 0.2, f"{a:.1f}", va="center", fontsize=9)
        ax.text(b + 0.3, i + 0.2, f"{b:.1f}", va="center", fontsize=9)
    ax.axvline(base.cv_K1, color="#1B7A70", ls=":", lw=1)
    ax.axvline(base.cv_K4, color="#B85C12", ls=":", lw=1)
    ax.set_yticks(y, df.phuong_an)
    ax.invert_yaxis()
    ax.set_xlim(60, 95)
    ax.set_xlabel("Độ chính xác CV 4-fold trên train (%)")
    ax.legend(loc="lower right")
    _save(fig, out_png, "Đối chiếu · Tổng hợp (mỗi dòng thay 1 bước so với cấu hình nhóm)")
