"""
Các hàm dùng chung cho BT1 -> BT4.

- Đọc dữ liệu nguyên âm (train 28 người / test 14 người).
- Phân đoạn tín hiệu thành tiếng nói (nguyên âm) và khoảng lặng dựa trên
  năng lượng ngắn hạn (Short-Time Energy, STE) - Chapter 6, Lecture 6.2.
  Ngưỡng được tìm tự động trên histogram của log-STE (phương pháp Otsu,
  không cần nhãn), sau đó hậu xử lý với ràng buộc khoảng lặng tối thiểu 300 ms.
- Lấy vùng ổn định (1/3 giữa) của nguyên âm.
- Vẽ / lưu ma trận nhầm lẫn có highlight.
"""
import os
import glob
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "Dataset_vowels")
TRAIN_DIR = os.path.join(DATA_DIR, "NguyenAmHuanLuyen-16k")
TEST_DIR = os.path.join(DATA_DIR, "NguyenAmKiemThu-16k")
RESULTS_DIR = os.path.join(ROOT, "results")

VOWELS = ["a", "e", "i", "o", "u"]
SR = 16000

# Tham số phân khung dùng chung cho phân đoạn
SEG_FRAME_MS = 25
SEG_HOP_MS = 10
MIN_SILENCE_MS = 300      # ràng buộc độ dài khoảng lặng tối thiểu (slide Chapter 6)
MIN_SPEECH_MS = 60        # bỏ các đoạn "tiếng nói" quá ngắn (tiếng click, nhiễu xung)


# ----------------------------------------------------------------------------
# Đọc dữ liệu
# ----------------------------------------------------------------------------
def list_vowel_files(split_dir):
    """Trả về list (path, speaker, vowel_label) - nhãn lấy từ tên file."""
    items = []
    for spk_dir in sorted(glob.glob(os.path.join(split_dir, "*"))):
        if not os.path.isdir(spk_dir):
            continue
        spk = os.path.basename(spk_dir)
        for v in VOWELS:
            p = os.path.join(spk_dir, f"{v}.wav")
            if os.path.exists(p):
                items.append((p, spk, v))
    return items


def load_wav(path):
    x, sr = sf.read(path, dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
        sr = SR
    x = x - np.mean(x)                       # bỏ thành phần DC
    peak = np.max(np.abs(x)) + 1e-12
    return x / peak, sr                      # chuẩn hoá biên độ về [-1, 1]


def frame_signal(x, frame_len, hop):
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    n = 1 + (len(x) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


# ----------------------------------------------------------------------------
# Thuật toán 1: Phân đoạn nguyên âm / khoảng lặng
# ----------------------------------------------------------------------------
def short_time_energy(x, sr=SR, frame_ms=SEG_FRAME_MS, hop_ms=SEG_HOP_MS):
    fl = int(sr * frame_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    frames = frame_signal(x, fl, hop)
    ste = np.sum(frames ** 2, axis=1)
    return ste, fl, hop


def otsu_threshold(values, nbins=100):
    """Ngưỡng Otsu trên histogram (cực đại phương sai giữa 2 lớp)."""
    hist, edges = np.histogram(values, bins=nbins)
    centers = (edges[:-1] + edges[1:]) / 2
    w = hist.astype(float) / hist.sum()
    w0 = np.cumsum(w)
    w1 = 1 - w0
    mu = np.cumsum(w * centers)
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu_t * w0 - mu) ** 2 / (w0 * w1)
    between = np.nan_to_num(between)
    return centers[np.argmax(between)]


def _runs(mask):
    """Các đoạn liên tiếp giá trị True: list (start, end) với end không bao gồm."""
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def segment_speech(x, sr=SR, return_details=False):
    """
    Phân đoạn tín hiệu thành tiếng nói / khoảng lặng.
    Trả về (start_sample, end_sample) của đoạn nguyên âm (đoạn tiếng nói dài nhất
    sau khi gộp các khoảng lặng < 300 ms).
    """
    ste, fl, hop = short_time_energy(x, sr)
    log_ste = 10 * np.log10(ste + 1e-10)
    thr = otsu_threshold(log_ste)
    is_speech = log_ste > thr

    # (1) Gộp: khoảng lặng ngắn hơn 300 ms nằm giữa 2 đoạn tiếng nói -> tiếng nói
    min_sil = int(np.ceil(MIN_SILENCE_MS / SEG_HOP_MS))
    runs = _runs(~is_speech)
    for s, e in runs:
        if s > 0 and e < len(is_speech) and (e - s) < min_sil:
            is_speech[s:e] = True
    # (2) Bỏ đoạn tiếng nói quá ngắn
    min_sp = int(np.ceil(MIN_SPEECH_MS / SEG_HOP_MS))
    sp_runs = [r for r in _runs(is_speech) if (r[1] - r[0]) >= min_sp]
    if not sp_runs:                       # dự phòng: lấy toàn bộ tín hiệu
        sp_runs = [(0, len(is_speech))]
    # (3) Nguyên âm = đoạn tiếng nói dài nhất
    s, e = max(sp_runs, key=lambda r: r[1] - r[0])
    start = s * hop
    end = min(len(x), (e - 1) * hop + fl)
    if return_details:
        return start, end, dict(log_ste=log_ste, thr=thr, hop=hop, fl=fl,
                                speech_runs=sp_runs)
    return start, end


def segment_word(x, sr=SR, margin_ms=50):
    """
    Phân đoạn 1 từ (BT4): từ có thể gồm nhiều đoạn tiếng nói (âm tắc, âm vô thanh, 2 âm tiết)
    -> lấy từ đầu đoạn tiếng nói đầu tiên tới cuối đoạn cuối cùng (sau khi bỏ đoạn quá ngắn),
    nới thêm margin để không cắt mất phụ âm đầu/cuối năng lượng thấp.
    """
    _, _, d = segment_speech(x, sr, return_details=True)
    runs = d["speech_runs"]
    hop, fl = d["hop"], d["fl"]
    s = runs[0][0] * hop
    e = min(len(x), (runs[-1][1] - 1) * hop + fl)
    m = int(sr * margin_ms / 1000)
    return max(0, s - m), min(len(x), e + m)


def stable_region(start, end):
    """Chia vùng nguyên âm thành 3 đoạn bằng nhau, lấy đoạn giữa."""
    L = end - start
    return start + L // 3, start + 2 * L // 3


def plot_segmentation(path, out_png, title=None):
    x, sr = load_wav(path)
    s, e, d = segment_speech(x, sr, return_details=True)
    ms, me = stable_region(s, e)
    t = np.arange(len(x)) / sr
    tf = (np.arange(len(d["log_ste"])) * d["hop"] + d["fl"] / 2) / sr
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax[0].plot(t, x, lw=0.6, color="#4a6fa5")
    ax[0].axvspan(s / sr, e / sr, color="#f4a261", alpha=0.25, label="Nguyên âm")
    ax[0].axvspan(ms / sr, me / sr, color="#2a9d8f", alpha=0.35, label="Vùng ổn định (1/3 giữa)")
    for b in (s, e):
        ax[0].axvline(b / sr, color="r", lw=1.2)
    ax[0].set_ylabel("Biên độ")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[0].set_title(title or os.path.relpath(path, DATA_DIR))
    ax[1].plot(tf, d["log_ste"], color="#264653")
    ax[1].axhline(d["thr"], color="r", ls="--", label=f"Ngưỡng Otsu = {d['thr']:.1f} dB")
    ax[1].set_ylabel("log-STE (dB)")
    ax[1].set_xlabel("Thời gian (s)")
    ax[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Đánh giá
# ----------------------------------------------------------------------------
def confusion(y_true, y_pred, labels):
    idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    return cm


def highlight_info(cm, labels):
    """Nguyên âm nhận dạng đúng nhiều nhất (theo tỉ lệ) và cặp nhầm lẫn nhiều nhất."""
    rec = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    best = int(np.argmax(rec))
    off = cm.copy()
    np.fill_diagonal(off, -1)
    i, j = np.unravel_index(np.argmax(off), off.shape)
    worst_cls = int(np.argmin(rec))
    best_all = [int(k) for k in np.where(np.isclose(rec, rec[best]))[0]]
    return dict(best=best, best_all=best_all, best_rate=rec[best], worst=worst_cls, worst_rate=rec[worst_cls],
                confused=(int(i), int(j)), confused_count=int(off[i, j]))


def plot_confusion(cm, labels, out_png, title, show_labels=None):
    info = highlight_info(cm, labels)
    n = len(labels)
    size = max(5, 0.32 * n + 2)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    ax.imshow(cm, cmap="Blues")
    show_text = n <= 20
    for i in range(n):
        for j in range(n):
            if show_text:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10 if n <= 10 else 7)
    for b in info["best_all"]:
        ax.add_patch(Rectangle((b - .5, b - .5), 1, 1, fill=False, ec="#2a9d8f", lw=3))
    w = info["worst"]
    ax.add_patch(Rectangle((w - .5, w - .5), 1, 1, fill=False, ec="#e76f51", lw=3))
    if info["confused_count"] > 0:
        i, j = info["confused"]
        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="#d00000", lw=3, ls="--"))
    tl = show_labels or [f"/{l}/" if len(l) == 1 else l for l in labels]
    ax.set_xticks(range(n), tl, rotation=90 if n > 10 else 0)
    ax.set_yticks(range(n), tl)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn đúng")
    acc = np.trace(cm) / cm.sum() * 100
    ax.set_title(f"{title}\nĐộ chính xác = {acc:.2f}%  |  xanh: đúng nhiều nhất, cam: đúng ít nhất,"
                 f"\nđỏ nét đứt: cặp nhầm nhiều nhất", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return info


def cm_markdown(cm, labels):
    info = highlight_info(cm, labels)
    tl = [f"/{l}/" if len(l) == 1 else l for l in labels]
    lines = ["| Nhãn đúng \\ Dự đoán | " + " | ".join(tl) + " |",
             "|---|" + "---|" * len(labels)]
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


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p
