"""
BT3 - Nhận dạng nguyên âm không phụ thuộc người nói dùng MFCC + HMM.

 1. Phân đoạn nguyên âm / khoảng lặng (giống BT1, BT2) -> chuỗi quan sát = MFCC của TOÀN BỘ nguyên âm.
 2. Mỗi nguyên âm 1 HMM trái-phải (GaussianHMM / GMMHMM, hiệp phương sai đường chéo),
    huấn luyện bằng EM (Baum-Welch) - dựa trên mã nguồn trên slide học phần.
 3. Nhận dạng: chọn nguyên âm có log P(O | lambda) lớn nhất.

Lựa chọn mô hình: 4-fold Cross-Validation theo người nói trên tập train (28 người -> 4 fold x 7 người),
lưới siêu tham số N_MFCC ∈ {13, 26, 39} x nStates ∈ {3, 4, 5} x nMixes ∈ {1, 2, 3} (27 cấu hình).
Sau đó huấn luyện lại (re-train) mô hình tối ưu trên TOÀN BỘ tập train và kiểm thử trên tập test.

Chạy:  python src/bt3_mfcc_hmm.py            (khoảng 10-20 phút với 2 CPU)
       python src/bt3_mfcc_hmm.py --quick    (lưới nhỏ để thử nhanh)
"""
import os
import sys
import time
import pickle
import argparse
import itertools
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (VOWELS, SR, TRAIN_DIR, TEST_DIR, RESULTS_DIR, ROOT, list_vowel_files, load_wav,
                    segment_speech, confusion, plot_confusion, cm_markdown, ensure_dir)
from features import mfcc_matrix, HOP_LEN
from hmm_utils import train_hmm, predict, plot_ll_curves, plot_viterbi

OUT = ensure_dir(os.path.join(RESULTS_DIR, "bt3_mfcc_hmm"))
MODEL_DIR = ensure_dir(os.path.join(ROOT, "models", "bt3"))
N_MFCC_OPTS = {13: 0, 26: 1, 39: 2}          # số chiều -> bậc đặc trưng động
N_STATES = [3, 4, 5]
N_MIXES = [1, 2, 3]
N_FOLDS = 4
SEED = 2026


def vowel_segment(path):
    x, sr = load_wav(path)
    s, e = segment_speech(x, sr)
    return x[s:e]


def fit_and_eval(train_seqs, eval_seqs, ns, nm):
    """train_seqs: {label: [seq]}, eval_seqs: list (label, seq)."""
    models = {v: train_hmm(train_seqs[v], ns, nm) for v in VOWELS}
    preds = [predict(models, VOWELS, s)[0] for _, s in eval_seqs]
    acc = np.mean([p == l for p, (l, _) in zip(preds, eval_seqs)]) * 100
    return acc, models, preds


def cv_job(dim, ns, nm, fold, folds, train, feats):
    va_spk = folds[fold]
    tr = {v: [feats[dim][p] for p, s, u in train if u == v and s not in va_spk] for v in VOWELS}
    va = [(u, feats[dim][p]) for p, s, u in train if s in va_spk]
    acc, _, _ = fit_and_eval(tr, va, ns, nm)
    return dict(N_MFCC=dim, nStates=ns, nMixes=nm, fold=fold, acc=acc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    dims = [13, 39] if args.quick else list(N_MFCC_OPTS)
    states = [3, 5] if args.quick else N_STATES
    mixes = [1, 2] if args.quick else N_MIXES

    train, test = list_vowel_files(TRAIN_DIR), list_vowel_files(TEST_DIR)
    segs = {p: vowel_segment(p) for p, _, _ in train + test}
    feats = {d: {p: mfcc_matrix(segs[p], 13, N_MFCC_OPTS[d]) for p in segs} for d in dims}
    print(f"Train {len(train)} | Test {len(test)} | độ dài chuỗi TB = "
          f"{np.mean([len(v) for v in feats[dims[0]].values()]):.1f} khung")

    # ---------------- Lựa chọn mô hình: k-fold CV theo người nói ----------------
    speakers = sorted(set(s for _, s, _ in train))
    rng = np.random.RandomState(SEED)
    perm = list(rng.permutation(speakers))
    folds = [perm[i::N_FOLDS] for i in range(N_FOLDS)]
    grid = list(itertools.product(dims, states, mixes))
    t0 = time.time()
    res = Parallel(n_jobs=args.jobs, verbose=0)(
        delayed(cv_job)(d, ns, nm, f, folds, train, feats) for d, ns, nm in grid for f in range(N_FOLDS))
    cv = pd.DataFrame(res).groupby(["N_MFCC", "nStates", "nMixes"]).acc.agg(["mean", "std"]).reset_index()
    cv = cv.rename(columns={"mean": "cv_acc", "std": "cv_std"}).round(2)
    print(f"CV xong trong {time.time() - t0:.0f}s")
    # Mô hình tối ưu: CV cao nhất; hoà -> ít tham số hơn (nStates*nMixes nhỏ, N_MFCC nhỏ)
    cv["n_params_rank"] = cv.nStates * cv.nMixes
    best = cv.sort_values(["cv_acc", "n_params_rank", "N_MFCC"], ascending=[False, True, True]).iloc[0]
    bd, bs, bm = int(best.N_MFCC), int(best.nStates), int(best.nMixes)
    print(f"Mô hình tối ưu theo CV: N_MFCC={bd}, nStates={bs}, nMixes={bm} (CV = {best.cv_acc:.2f}%)")

    # ---------------- Re-train mô hình tối ưu trên toàn bộ train, test ----------------
    tr_all = {v: [feats[bd][p] for p, s, u in train if u == v] for v in VOWELS}
    te = [(u, feats[bd][p]) for p, s, u in test]
    acc, models, preds = fit_and_eval(tr_all, te, bs, bm)
    with open(os.path.join(MODEL_DIR, "best_models.pkl"), "wb") as f:
        pickle.dump(dict(models=models, labels=VOWELS, N_MFCC=bd, nStates=bs, nMixes=bm), f)
    rows = []
    for (p, s, u), pr, (_, seq) in zip(test, preds, te):
        sc = predict(models, VOWELS, seq)[1]
        rows.append(dict(file=os.path.relpath(p, os.path.dirname(TEST_DIR)), speaker=s, label=u, pred=pr,
                         result="Đúng" if pr == u else "Sai",
                         **{f"logL_{v}": round(float(x), 2) for v, x in zip(VOWELS, sc)}))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "predictions_test_best.csv"), index=False, encoding="utf-8-sig")
    print(f"Test accuracy (mô hình tối ưu) = {acc:.2f}%")

    cm = confusion(df.label, df.pred, VOWELS)
    plot_confusion(cm, VOWELS, os.path.join(OUT, "confusion_best.png"),
                   f"BT3 - MFCC + HMM (N_MFCC={bd}, nStates={bs}, nMixes={bm})")
    md, info = cm_markdown(cm, VOWELS)
    plot_ll_curves(models, VOWELS, os.path.join(OUT, "loglikelihood_EM.png"),
                   f"BT3 - Hội tụ của EM (Baum-Welch) khi huấn luyện HMM mỗi nguyên âm "
                   f"(N_MFCC={bd}, nStates={bs}, nMixes={bm})")

    # Viterbi trên 5 mẫu test ngẫu nhiên
    vit_dir = ensure_dir(os.path.join(OUT, "viterbi"))
    pick = np.random.RandomState(SEED).choice(len(test), 5, replace=False)
    vit_rows = []
    for k, i in enumerate(pick):
        p, s, u = test[i]
        raw = mfcc_matrix(segs[p], 13, 0)
        pr, st, lp = plot_viterbi(raw, feats[bd][p], segs[p], SR, HOP_LEN, models, VOWELS, u,
                                  os.path.join(vit_dir, f"viterbi_{k + 1}_{s}_{u}.png"),
                                  f"Mẫu {k + 1}: {s}/{u}.wav")
        vit_rows.append(dict(sample=f"{s}/{u}.wav", label=u, pred=pr, viterbi_logp=round(lp, 2),
                             states="".join(str(x + 1) for x in st)))
    pd.DataFrame(vit_rows).to_csv(os.path.join(OUT, "viterbi_samples.csv"), index=False, encoding="utf-8-sig")

    # Tham khảo: độ chính xác test của tất cả cấu hình (huấn luyện trên toàn bộ train)
    ref = Parallel(n_jobs=args.jobs)(
        delayed(lambda d, ns, nm: dict(N_MFCC=d, nStates=ns, nMixes=nm, test_acc=round(fit_and_eval(
            {v: [feats[d][p] for p, s, u in train if u == v] for v in VOWELS},
            [(u, feats[d][p]) for p, s, u in test], ns, nm)[0], 2)))(d, ns, nm) for d, ns, nm in grid)
    table = cv.drop(columns="n_params_rank").merge(pd.DataFrame(ref), on=["N_MFCC", "nStates", "nMixes"])
    table.to_csv(os.path.join(OUT, "grid_cv_and_test.csv"), index=False)

    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# BT3 - Nhận dạng nguyên âm dùng MFCC + HMM\n\n")
        f.write(f"- {N_FOLDS}-fold CV theo người nói trên 28 người train: " +
                "; ".join(f"fold {i + 1}: {', '.join(sorted(fl))}" for i, fl in enumerate(folds)) + "\n")
        f.write("- HMM trái-phải, hiệp phương sai đường chéo, EM tối đa 100 vòng, tol = 1e-3\n\n")
        f.write("## Độ chính xác CV (%) theo {N_MFCC, nStates, nMixes}\n\n")
        for d in dims:
            pv = cv[cv.N_MFCC == d].pivot(index="nMixes", columns="nStates", values="cv_acc")
            pv.columns = [f"nStates={c}" for c in pv.columns]
            f.write(f"### N_MFCC = {d}\n\n" + pv.to_markdown() + "\n\n")
        f.write(f"**Mô hình tối ưu (CV): N_MFCC = {bd}, nStates = {bs}, nMixes = {bm} — "
                f"CV = {best.cv_acc:.2f}% ± {best.cv_std:.2f}**\n\n")
        f.write(f"## Kiểm thử mô hình tối ưu (re-train trên toàn bộ 28 người): **{acc:.2f}%**\n\n{md}\n\n")
        f.write("- ✅ Nhận dạng đúng nhiều nhất: " + ", ".join(f"/{VOWELS[k]}/" for k in info["best_all"])
                + f" ({info['best_rate'] * 100:.1f}%)\n")
        f.write(f"- ⚠️ Nhận dạng đúng ít nhất: /{VOWELS[info['worst']]}/ ({info['worst_rate'] * 100:.1f}%)\n")
        if info["confused_count"]:
            i, j = info["confused"]
            f.write(f"- ❌ Nhầm nhiều nhất: /{VOWELS[i]}/ → /{VOWELS[j]}/ ({info['confused_count']} lần)\n")
        f.write("\n## Tham khảo: CV và test của cả 27 cấu hình\n\n" + table.to_markdown(index=False) + "\n")
    print(cm)


if __name__ == "__main__":
    main()
