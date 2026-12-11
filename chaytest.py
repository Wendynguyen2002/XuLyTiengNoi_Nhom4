"""BT4 — BƯỚC 3: Test 52 từ tại buổi thi, KHÔNG huấn luyện lại.
A/B dùng hàm từ xulytrain (cùng cấu hình đã lưu trong manifest); C nạp 52 HMM; D nhận dạng, đánh giá, Viterbi.

Cách chạy:
    python chaytest.py --test <thư_mục_test>
    python chaytest.py --test <thư_mục_test> --labels-csv dapan.csv     # nếu GV phát đáp án riêng

Nhãn đúng của file test được lấy theo thứ tự ưu tiên:
    1. --labels-csv  (mỗi dòng: tên_file,mã_hoặc_từ   ví dụ: U35.wav,VC035   hoặc   U35.wav,Không)
    2. tên file đúng quy ước train: 1–2 chữ cái người nói + số thứ tự từ 1..52   (U35.wav, U_35.wav, U/U35.wav)
    3. không đọc được → file vẫn được NHẬN DẠNG, chỉ không tính vào độ chính xác / ma trận nhầm lẫn.
"""
from xulytrain import (Config, load_wav, extract, count_phonemes, Model, write_csv, acc, ROOT, OUT,
                       confusion, save, SR, plt)
import argparse, csv, json, hashlib, re, unicodedata
from pathlib import Path
import numpy as np


# ============================================================================
# A1 — Liệt kê WAV test và đọc nhãn (nếu có)
# Không bao giờ dừng chương trình chỉ vì tên file lạ.
# ============================================================================
NAME_RE = re.compile(r'([A-Za-z]{1,2})[_-]?(\d{1,2})')        # đúng quy ước train: A01 … T52


def _norm(s):
    return unicodedata.normalize('NFC', s.strip().lower())


def read_labels_csv(path, lab):
    """Đọc đáp án GV phát: tên_file,mã (VC035) hoặc tên_file,từ (Không)."""
    word2code = {_norm(w): k for k, w in lab.items()}
    out = {}
    with open(path, encoding='utf-8-sig', newline='') as f:
        for row in csv.reader(f):
            if len(row) < 2 or not row[0].strip():
                continue
            name, val = Path(row[0].strip()).name, row[1].strip()
            code = val.upper() if val.upper() in lab else word2code.get(_norm(val))
            if code is None and val.isdigit() and f'VC{int(val):03}' in lab:
                code = f'VC{int(val):03}'
            if code is None:
                print(f'CẢNH BÁO: --labels-csv có nhãn lạ "{val}" cho {name}, bỏ qua dòng này')
                continue
            out[name.lower()] = code
    return out


def list_test(root, lab, labels_csv=None, strict=False):
    files = sorted(p for p in Path(root).rglob('*') if p.suffix.lower() == '.wav')
    if not files:
        raise ValueError(f'Không tìm thấy file .wav nào trong {root}')
    ext = read_labels_csv(labels_csv, lab) if labels_csv else {}
    items, unknown = [], []
    for p in files:
        code, sp = None, None
        m = NAME_RE.fullmatch(p.stem)
        if m and f'VC{int(m[2]):03}' in lab:
            sp, code = m[1].upper(), f'VC{int(m[2]):03}'
        if p.name.lower() in ext:                         # đáp án GV ưu tiên hơn tên file
            code = ext[p.name.lower()]
        if sp is None:
            sp = p.parent.name if p.parent != Path(root) else '?'
        if code is None:
            unknown.append(p.name)
        items.append((p, sp, code))
    if unknown:
        msg = f'{len(unknown)}/{len(items)} file không đọc được nhãn từ tên (vd: {unknown[:3]})'
        if strict:
            raise ValueError(msg + ' — bỏ --strict-names hoặc dùng --labels-csv')
        print(f'CẢNH BÁO: {msg} → vẫn nhận dạng, không tính vào độ chính xác.')
    return items


# ============================================================================
# D1 — Nhận dạng: Forward trên 52 HMM, argmax log-likelihood (bài toán đánh giá)
# ============================================================================
def recognize(models, items, F, lab):
    codes = sorted(models)
    X = np.concatenate([F[p] for p, _, _ in items])
    lens = np.array([len(F[p]) for p, _, _ in items], dtype=np.int64)
    scores = np.stack([models[k].score_many(X, lens) for k in codes], axis=1)
    rows = []
    for (p, s, k), sc in zip(items, scores):
        i = int(np.argmax(sc))
        pred = codes[i]
        top = np.argsort(sc)[::-1]
        rows.append(dict(file=p.name, speaker=s, label_code=k or '', label=lab[k] if k else '',
                         pred_code=pred, pred=lab[pred],
                         result=('Đúng' if k == pred else 'Sai') if k else 'chưa có nhãn',
                         correct=int(k == pred) if k else '',
                         log_likelihood=float(sc[i]), margin_top2=float(sc[top[0]] - sc[top[1]]),
                         top2=lab[codes[top[1]]]))
    return rows, scores


# ============================================================================
# VẼ HÌNH D3 — Viterbi
# Waveform, MFCC39, chuỗi state, top 5 log-likelihood.
# ============================================================================
def viterbi_plot(x, X, d, c, model, sc, codes, lab, true, pred, path):
    val, states = model.decode(X)
    h = c.hop_ms / 1000
    centers = (np.arange(len(X)) * c.hop_ms + c.frame_ms / 2) / 1000
    fig, ax = plt.subplots(4, 1, figsize=(11, 8))
    ax[0].plot(np.arange(d['e'] - d['s']) / SR, x[d['s']:d['e']], lw=.6)
    tt = lab[true] if true else '(chưa có nhãn)'
    ax[0].set_title(f'True: {tt} | Pred: {lab[pred]} | Viterbi log-prob {val:.1f}')
    ax[0].set_xlabel('Time in word (s)')
    ax[1].imshow(X.T, aspect='auto', origin='lower', extent=[centers[0] - h / 2, centers[-1] + h / 2, -.5, 38.5])
    ax[1].set(ylabel='MFCC39', xlabel='Time in word (s)')
    ax[2].step(centers, states + 1, where='mid')
    ax[2].set(xlabel='Time in word (s)', ylabel='State', yticks=range(1, len(model.means) + 1))
    ix = np.argsort(sc)[-5:]
    ax[3].barh([lab[codes[i]] for i in ix], sc[ix])
    ax[3].set_xlabel('Forward log-likelihood (top 5)')
    save(fig, path)
    return val, states, centers


# ============================================================================
# D — CHƯƠNG TRÌNH TEST CHÍNH
# Không gọi fit. Dùng đúng tham số và model Train.
# ============================================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test', type=Path, default=ROOT / 'Dataset_words' / 'test')
    p.add_argument('--out', type=Path, default=OUT, help='Thư mục model đã train (chứa manifest.json, models.npz)')
    p.add_argument('--labels-csv', type=Path, help='Đáp án GV phát riêng: tên_file,mã_hoặc_từ')
    p.add_argument('--strict-names', action='store_true', help='Dừng nếu có file không đọc được nhãn')
    p.add_argument('--n-viterbi', type=int, default=5, help='Số mẫu ngẫu nhiên vẽ Viterbi (đề: 5)')
    p.add_argument('--demo', action='store_true', help='Chạy thử trên file lấy từ Train (không phải test chính thức)')
    p.add_argument('--allow-reused-speaker-ids', action='store_true', help='(giữ để tương thích, không còn bắt buộc)')
    a = p.parse_args()

    # A1 / C1 — manifest, cấu hình đã chọn, danh sách test
    manifest = json.loads((a.out / 'manifest.json').read_text(encoding='utf8'))
    lab = manifest['labels']
    c = Config(**manifest['config'])
    items = list_test(a.test, lab, a.labels_csv, a.strict_names)
    notes = []
    if manifest.get('smoke') and not a.demo:
        raise ValueError('Model đang là bản --smoke (3 vòng EM), hãy chạy xulytrain.py đầy đủ trước khi test chính thức')
    overlap = sorted({s for _, s, _ in items} & set(manifest['train_speakers']))
    if overlap:
        notes.append(f'Mã người nói trùng chữ cái với train: {overlap} (chỉ cảnh báo; có thể là người khác dùng lại mã)')
    if 'train_audio_sha256' in manifest:
        known = set(manifest['train_audio_sha256'])
        dup = [q.name for q, _, _ in items if hashlib.sha256(q.read_bytes()).hexdigest() in known]
        if dup:
            notes.append(f'{len(dup)} file test GIỐNG HỆT file train (vd {dup[:3]}) — kết quả trên các file này không khách quan')
    for n in notes:
        print('CẢNH BÁO:', n)

    # C2 — nạp và kiểm tra 52 HMM
    file = a.out / 'models.npz'
    assert hashlib.sha256(file.read_bytes()).hexdigest() == manifest['model_sha256'], 'Model không khớp manifest'
    with np.load(file, allow_pickle=False) as z:
        models = {k: Model(*(z[f'{k}_{n}'] for n in ('means', 'covars', 'weights', 'pstay'))) for k in lab}
        mu, sd = z['mu'], z['sd']
    for k, m in models.items():
        if m.means.shape != (max(3, manifest['states_per_phone'] * count_phonemes(lab[k])), manifest['nMixes'], 39):
            raise ValueError(f'Model sai cấu hình: {k}')

    # A2–A5 / B — BƯỚC 3a: xử lý test cùng cấu hình train; file lỗi thì ghi lại, không dừng cả bài
    F, meta, ok, waves = {}, [], [], {}
    for path, s, k in items:
        try:
            x = load_wav(path)
            X, d = extract(x, c)
            F[path] = (X - mu) / sd
            waves[path] = (x, d)
            meta.append(dict(file=path.name, **d))
            ok.append((path, s, k))
        except Exception as e:
            print(f'CẢNH BÁO: bỏ qua {path.name}: {e}')
            meta.append(dict(file=path.name, error=str(e)))
    if not ok:
        raise ValueError('Không xử lý được file test nào')

    # D1 — BƯỚC 3b: nhận dạng
    rows, scores = recognize(models, ok, F, lab)
    tag = 'demo' if a.demo else 'test'
    folder = a.out / tag
    folder.mkdir(exist_ok=True)
    write_csv(folder / 'predictions.csv', rows)
    write_csv(folder / 'segmentation.csv', meta)
    labeled = [r for r in rows if r['label_code']]
    if labeled:
        confusion(labeled, lab, folder, tag)
        for field in ('speaker', 'label_code'):
            write_csv(folder / f'accuracy_by_{field}.csv',
                      [{field: k, 'n': len(rr), 'accuracy': acc(rr)} for k in sorted({r[field] for r in labeled})
                       for rr in [[r for r in labeled if r[field] == k]]])

    # D3 — BƯỚC 3c: Viterbi của mô hình được chọn, n mẫu ngẫu nhiên (ít file hơn thì vẽ hết)
    rng = np.random.default_rng(2026)
    n = min(a.n_viterbi, len(ok))
    picks = rng.choice(len(ok), n, replace=False)
    codes = sorted(lab)
    vit = []
    for j, i in enumerate(picks, 1):
        path, s, k = ok[i]
        pred = rows[i]['pred_code']
        x, d = waves[path]
        val, states, centers = viterbi_plot(x, F[path], d, c, models[pred], scores[i], codes, lab, k, pred,
                                            folder / f'viterbi_{j}_{path.stem}.png')
        vit.extend(dict(file=path.name, true=lab[k] if k else '', pred=lab[pred], frame=t, time_s=float(tm),
                        state=int(q) + 1, viterbi_score=float(val)) for t, (tm, q) in enumerate(zip(centers, states)))
    write_csv(folder / 'viterbi_paths.csv', vit)

    # D4 — tổng kết
    lines = [f'{tag}: {len(ok)} file được nhận dạng (bỏ qua {len(items) - len(ok)} file lỗi)']
    if labeled:
        lines.append(f'Độ chính xác: {acc(labeled):.2f}% ({sum(r["correct"] for r in labeled)}/{len(labeled)} file có nhãn)')
    if len(labeled) < len(rows):
        lines.append(f'{len(rows) - len(labeled)} file chưa có nhãn: xem cột pred trong predictions.csv')
    lines += [f'Viterbi: {n} mẫu ngẫu nhiên'] + [f'CẢNH BÁO: {x}' for x in notes]
    (folder / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf8')
    print('\n'.join(lines))
    print(f'Kết quả: {folder}')


if __name__ == "__main__":
    main()
