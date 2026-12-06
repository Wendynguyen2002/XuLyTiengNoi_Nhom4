"""
Tiện ích HMM dùng chung cho BT3 (nguyên âm) và BT4 (từ rời rạc).
Dựa trên mã nguồn Python trên slide học phần
(https://github.com/tunghia1890/101_HMMSpeechRecognition): HMM trái-phải (left-to-right),
startprob = [1, 0, ...], ma trận chuyển trạng thái 2 đường chéo (a_ii = a_i,i+1 = 0.5).
Mở rộng: GMMHMM (nMixes phân phối Gauss / trạng thái, ma trận hiệp phương sai đường chéo).
"""
import warnings
import logging
import numpy as np
from hmmlearn import hmm

logging.getLogger("hmmlearn").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")


def left_right_params(n_states, p_stay=0.5):
    start = np.zeros(n_states)
    start[0] = 1.0
    trans = np.zeros((n_states, n_states))
    np.fill_diagonal(trans, p_stay)
    np.fill_diagonal(trans[:, 1:], 1 - p_stay)
    trans[-1, -1] = 1.0
    return start, trans


def _valid(model):
    ok = np.all(np.isfinite(model.startprob_)) and np.all(np.isfinite(model.transmat_))
    ok = ok and np.all(np.isfinite(model.means_)) and np.all(np.isfinite(model.covars_))
    if hasattr(model, "weights_"):
        ok = ok and np.all(np.isfinite(model.weights_))
    ok = ok and np.allclose(model.transmat_.sum(axis=1), 1.0) and np.isclose(model.startprob_.sum(), 1.0)
    return bool(ok)


def _repair(model):
    """Trạng thái không được dùng (hàng ma trận chuyển = 0) -> cho tự lặp, để mô hình hợp lệ."""
    T = np.nan_to_num(model.transmat_)
    for i in range(T.shape[0]):
        if not np.isclose(T[i].sum(), 1.0):
            T[i] = 0
            T[i, i] = 1.0
    model.transmat_ = T
    return model


def train_hmm(seqs, n_states, n_mix, n_iter=100, tol=1e-3, seed=42, max_retry=5):
    """Huấn luyện có kiểm tra: nếu EM bị suy biến (NaN) thì khởi tạo lại với seed khác."""
    for r in range(max_retry):
        model = _train_hmm_once(seqs, n_states, n_mix, n_iter, tol, seed + 1000 * r)
        if _valid(model):
            return model
    model = _repair(model)
    if _valid(model):
        return model
    if n_mix > 1:   # dữ liệu không đủ cho nhiều thành phần Gauss -> giảm nMixes
        return train_hmm(seqs, n_states, n_mix - 1, n_iter, tol, seed, max_retry)
    warnings.warn("EM suy biến - dùng mô hình khởi tạo flat-start (không EM)")
    return _train_hmm_once(seqs, n_states, 1, n_iter=0, tol=tol, seed=seed)


def _flat_start(seqs, n_states, n_mix, seed):
    """
    Khởi tạo kiểu HTK (flat start / uniform segmentation): chia đều mỗi chuỗi thành n_states đoạn,
    tham số Gauss của trạng thái j ước lượng từ các khung thuộc đoạn j (GMM: k-means trong đoạn).
    Ổn định hơn khởi tạo k-means toàn cục cho HMM trái-phải.
    """
    from sklearn.cluster import KMeans
    D = seqs[0].shape[1]
    buckets = [[] for _ in range(n_states)]
    for sq in seqs:
        bounds = np.linspace(0, len(sq), n_states + 1).astype(int)
        for j in range(n_states):
            seg = sq[bounds[j]:max(bounds[j + 1], bounds[j] + 1)]
            buckets[j].append(seg)
    gvar = np.var(np.vstack(seqs), axis=0) + 1e-3
    means = np.zeros((n_states, n_mix, D))
    covars = np.zeros((n_states, n_mix, D))
    weights = np.full((n_states, n_mix), 1.0 / n_mix)
    for j in range(n_states):
        X = np.vstack(buckets[j])
        v = np.maximum(np.var(X, axis=0), 0.01 * gvar) if len(X) > 1 else gvar
        if n_mix == 1 or len(X) < 2 * n_mix:
            means[j, :] = X.mean(axis=0)
            covars[j, :] = v
        else:
            km = KMeans(n_clusters=n_mix, n_init=3, random_state=seed).fit(X)
            for m in range(n_mix):
                Xm = X[km.labels_ == m]
                means[j, m] = Xm.mean(axis=0) if len(Xm) else X.mean(axis=0)
                covars[j, m] = np.maximum(np.var(Xm, axis=0), 0.01 * gvar) if len(Xm) > 1 else v
                weights[j, m] = max(len(Xm), 1) / len(X)
            weights[j] /= weights[j].sum()
    return means, covars, weights


def _train_hmm_once(seqs, n_states, n_mix=1, n_iter=100, tol=1e-3, seed=42):
    start, trans = left_right_params(n_states)
    means, covars, weights = _flat_start(seqs, n_states, n_mix, seed)
    if n_mix == 1:
        model = hmm.GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=n_iter,
                                tol=tol, init_params="", params="stmc", random_state=seed,
                                min_covar=1e-3)
        model.means_ = means[:, 0]
        model.covars_ = covars[:, 0]
    else:
        model = hmm.GMMHMM(n_components=n_states, n_mix=n_mix, covariance_type="diag",
                           n_iter=n_iter, tol=tol, init_params="", params="stmcw",
                           random_state=seed, min_covar=1e-3)
        model.means_ = means
        model.covars_ = covars
        model.weights_ = weights
    model.startprob_ = start
    model.transmat_ = trans
    X = np.vstack(seqs)
    lengths = [len(s) for s in seqs]
    try:
        model.fit(X, lengths)
    except Exception:
        pass            # sẽ bị _valid() phát hiện và thử lại
    return model


def ll_history(model):
    """Giá trị hàm mục tiêu log-likelihood qua các vòng lặp EM."""
    return list(model.monitor_.history)


def predict(models, labels, seq):
    """Bài toán đánh giá: chọn mô hình có log P(O | lambda) lớn nhất."""
    scores = np.array([models[l].score(seq) for l in labels])
    return labels[int(np.argmax(scores))], scores


class Standardizer:
    """Chuẩn hoá z-score theo từng chiều, tham số ước lượng trên tập huấn luyện."""

    def fit(self, seqs):
        X = np.vstack(seqs)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-8
        return self

    def __call__(self, seq):
        return (seq - self.mu) / self.sd


# ----------------------------------------------------------------------------
# Vẽ hình
# ----------------------------------------------------------------------------
def plot_ll_curves(models, labels, out_png, title, ncols=5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(labels)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows), squeeze=False)
    for k, l in enumerate(labels):
        ax = axes[k // ncols][k % ncols]
        h = ll_history(models[l])
        ax.plot(range(1, len(h) + 1), h, "-o", ms=2.5, lw=1.2, color="#264653")
        ax.set_title(f"{l}  ({len(h)} vòng)", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.suptitle(title + "\n(trục x: vòng lặp EM, trục y: tổng log-likelihood trên tập huấn luyện)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def plot_viterbi(seq_raw, seq_model, y_wave, sr, hop, models, labels, true_label, out_png, title):
    """
    Trực quan hoá chuỗi trạng thái tối ưu (Viterbi) của mô hình thắng cuộc:
    dạng sóng + ảnh phổ MFCC + chuỗi trạng thái, và điểm log-likelihood của các mô hình.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pred, scores = predict(models, labels, seq_model)
    m = models[pred]
    logp, states = m.decode(seq_model, algorithm="viterbi")
    n_states = m.n_components
    T = len(states)
    cmap = plt.get_cmap("tab10")
    fig = plt.figure(figsize=(12, 7.2))
    gs = fig.add_gridspec(4, 2, width_ratios=[3.2, 1], height_ratios=[1, 1.3, 1, 0.01])
    ax0 = fig.add_subplot(gs[0, 0])
    t = np.arange(len(y_wave)) / sr
    ax0.plot(t, y_wave, lw=0.5, color="#555")
    for k in range(T):
        ax0.axvspan(k * hop / sr, (k + 1) * hop / sr, color=cmap(states[k] % 10), alpha=0.18, lw=0)
    ax0.set_xlim(0, T * hop / sr)
    ax0.set_ylabel("Biên độ")
    ax0.set_title(f"{title} - chuỗi trạng thái Viterbi của HMM '{pred}' "
                  f"({n_states} trạng thái, log P* = {logp:.1f})", fontsize=10)
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.imshow(seq_raw[:, :13].T, aspect="auto", origin="lower", cmap="viridis",
               extent=[0, T, -0.5, 12.5])
    ax1.set_ylabel("MFCC c0..c12")
    ax2 = fig.add_subplot(gs[2, 0], sharex=ax1)
    ax2.step(np.arange(T) + 0.5, states + 1, where="mid", color="k", lw=1.5)
    for k in range(T):
        ax2.axvspan(k, k + 1, color=cmap(states[k] % 10), alpha=0.35, lw=0)
    ax2.set_yticks(range(1, n_states + 1))
    ax2.set_ylim(0.5, n_states + 0.5)
    ax2.set_ylabel("Trạng thái")
    ax2.set_xlabel("Chỉ số khung (10 ms/khung)")
    ax3 = fig.add_subplot(gs[0:3, 1])
    order = np.argsort(scores)[::-1][:10]
    cols = ["#2a9d8f" if labels[i] == true_label else ("#e76f51" if labels[i] == pred else "#a8a8a8")
            for i in order]
    ax3.barh(range(len(order)), scores[order] - scores[order].min() + 1, color=cols)
    ax3.set_yticks(range(len(order)), [labels[i] for i in order], fontsize=8)
    ax3.invert_yaxis()
    ax3.set_xlabel("log P(O|λ) - min + 1")
    ax3.set_title(f"Dự đoán: {pred} | Đúng: {true_label}\n"
                  f"{'ĐÚNG' if pred == true_label else 'SAI'} (xanh = nhãn đúng)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return pred, states, logp
