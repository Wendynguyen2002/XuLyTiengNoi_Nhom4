"""BT2 — Train MFCC13 + Mean/K-means. Không đọc Test, không CV.
Nguồn: đề BT2 mục 1, 2a-d, nâng cao; Chapter 6 slide 19–25;
CITA 2021 mục 2, 3.1 (Hình 2), 4.2, 4.3; CMU slide 16–49.
"""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[var]='1'
import argparse, json, csv, hashlib
from pathlib import Path
from dataclasses import dataclass, asdict, replace
import numpy as np
import soundfile as sf
import librosa
from scipy.signal import get_window
from sklearn.cluster import kmeans_plusplus
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'Dataset_vowels'; OUT=ROOT/'results_bt2'; SR=16000
VOWELS=list('aeiou')
# K=1: Mean đối chứng; K=2..5: khảo sát K-means theo đề BT2.
KS=tuple(range(1,6))
COLORS=['#C44E52','#DD8452','#55A868','#4C72B0','#8172B3']
@dataclass(frozen=True)
class Config:
    frame_ms:int=25; hop_ms:int=10
    pre:float=0.; window:str='hamming'; n_fft:int=512; n_mels:int=40
    power:int=2
BASE=Config()
def experiments():
    # Đối chứng một nhóm tham số/lần; frame/hop khảo sát đủ 3 x 2.
    yield 'BASE',BASE
    for f in (20,25,30):
        for h in (10,20):
            if (f,h)!=(25,10): yield f'B_frame{f}_hop{h}',replace(BASE,frame_ms=f,hop_ms=h)
    yield 'B_pre097',replace(BASE,pre=.97)
    for w in ('hann','boxcar'): yield f'B_window_{w}',replace(BASE,window=w)
    for n in (1024,2048): yield f'B_fft{n}',replace(BASE,n_fft=n)
    for n in (26,64): yield f'B_mel{n}',replace(BASE,n_mels=n)
    yield 'B_magnitude_CITA',replace(BASE,power=1)
def list_files(folder):
    folder=Path(folder); items=[(p,p.parent.name,p.stem.lower()) for p in sorted(folder.glob('*/*.wav'))]
    if not items: raise ValueError(f'Không tìm thấy WAV: {folder}')
    for s in {s for _,s,_ in items}:
        if sorted(v for _,sp,v in items if sp==s)!=VOWELS: raise ValueError(f'Speaker thiếu/trùng nhãn: {s}')
    return items
# BƯỚC 1a–1d: giữ nguyên hàm xử lý từ common.py của source gốc.
SEG_FRAME_MS = 25
SEG_HOP_MS = 10
MIN_SILENCE_MS = 300
MIN_SPEECH_MS = 60
def _old_load_wav(path):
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


def load_wav(path):
    return _old_load_wav(path)[0]


def frames(x,n,h):
    return frame_signal(x,n,h)


def segment(x,c):
    # Adapter cho các hình và CSV; không thay đổi thuật toán phân đoạn.
    s,e,d=segment_speech(x,SR,return_details=True)
    raw=d['log_ste']>d['thr']
    mask=np.zeros(len(raw),dtype=bool)
    for a,b in d['speech_runs']: mask[a:b]=True
    # Không suy diễn cờ fallback nếu source gốc không cung cấp.
    return s,e,dict(E=d['log_ste'],T=d['thr'],raw=raw,mask=mask,extra='Original common.py',fallback='not_recorded')

def extract(x,c,detail=False):
    # BƯỚC 2a: FIX 1/3 giữa; không lấy thêm mẫu ngoài vùng ổn định.
    s,e,d=segment(x,c); a=s+(e-s)//3; b=s+2*(e-s)//3; y=x[a:b].copy()
    if not len(y): raise ValueError('Vùng ổn định rỗng')
    
    # BƯỚC 2b(i): tiền nhấn mạnh, phân khung, cửa sổ (CITA 3.1/Hình 2).
    yp=y.copy(); yp[1:]=y[1:]-c.pre*y[:-1]; n=c.frame_ms*16; h=c.hop_ms*16
    F=frames(yp,n,h); W=F*get_window(c.window,n,fftbins=True)
    # BƯỚC 2b(ii): FFT trên cùng các frame thật, zero-padding từng frame.
    P=abs(np.fft.rfft(W,n=c.n_fft,axis=1))**c.power
    # BƯỚC 2b(iii): Mel -> log -> DCT bằng librosa, FIX N_MFCC=13.
    bank=librosa.filters.mel(sr=SR,n_fft=c.n_fft,n_mels=c.n_mels); mel=bank@P.T
    log=librosa.power_to_db(mel,ref=1.0,top_db=80) if c.power==2 else librosa.amplitude_to_db(mel,ref=1.0,top_db=80)
    M=librosa.feature.mfcc(S=log,n_mfcc=13,dct_type=2,norm='ortho').T
    if M.shape[1]!=13 or not np.isfinite(M).all(): raise ValueError('MFCC không hợp lệ')
    return M,dict(s=s,e=e,a=a,b=b,seg=d,y=y,yp=yp,F=F,W=W,P=P,bank=bank,mel=mel,log=log) if detail else dict(s=s,e=e,a=a,b=b,fallback=d['fallback'],extra=d['extra'])
def euclidean(C,v):
    # BƯỚC 3: tự cài đặt Euclidean (5 hoặc 5K khoảng cách).
    return np.sqrt(np.sum((C-v[None,:])**2,axis=1))
def predict(C,lab,M):
    dist=euclidean(C,M.mean(axis=0)); j=int(np.argmin(dist)); return str(lab[j]),dist,j
def lloyd(X,K,seed=0):
    # BƯỚC 2d nâng cao: K-means++ + Lloyd, 10 init, giữ lịch sử fit tốt nhất.
    rng=np.random.RandomState(seed); best=None
    for _ in range(10):
        C,_=kmeans_plusplus(X,n_clusters=K,random_state=int(rng.randint(2**31-1))); hist=[]
        for it in range(301):
            dist=((X[:,None,:]-C[None,:,:])**2).sum(axis=2); labels=dist.argmin(axis=1); inertia=float(dist[np.arange(len(X)),labels].sum()); hist.append((C.copy(),inertia))
            if it==300: break
            new=np.array([X[labels==k].mean(axis=0) if np.any(labels==k) else C[k] for k in range(K)])
            if np.array_equal(new,C): break
            C=new
        if best is None or inertia<best[1][-1][1]: best=(C.copy(),hist)
    return best
def templates(items,F):
    # BƯỚC 2c: Mean từng file/người; 2d: Mean đều theo người.
    by={v:np.vstack([F[i] for i,(_,_,u) in enumerate(items) if u==v]) for v in VOWELS}
    C=np.vstack([np.mean([F[i].mean(axis=0) for i,(_,_,u) in enumerate(items) if u==v],axis=0) for v in VOWELS]); models={1:(C,np.array(VOWELS))}; histories={}
    for k in KS[1:]:
        fitted=[lloyd(by[v],k) for v in VOWELS]; models[k]=(np.vstack([a[0] for a in fitted]),np.repeat(VOWELS,k)); histories[k]=[a[1] for a in fitted]
    return models,histories,by
def write_csv(path,rows):
    if rows:
        with open(path,'w',encoding='utf-8-sig',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def savefig(fig, path, note=''):
    """Lưu hình và chừa mép dưới cho chú thích dùng trên slide."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if note:
        fig.text(.5, .015, note, ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05 if note else 0, 1, .95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ==================== CODE VẼ A, B: MỘT FILE XUYÊN SUỐT ====================
# Các hàm vẽ chỉ đọc kết quả extract(); không thay đổi đặc trưng hay mô hình.
def plot_steps(x, M, d, c, folder, sample_name=''):
    """A: phân đoạn. B: MFCC. Các bước phổ dùng cùng một frame giữa."""
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(len(x)) / SR
    frame_index = len(M) // 2
    frame_number = frame_index + 1
    frame_len = c.frame_ms * SR // 1000
    hop = c.hop_ms * SR // 1000
    freq = np.fft.rfftfreq(c.n_fft, 1 / SR)
    sample_note = f'File: {sample_name} | fs={SR} Hz'

    # VẼ A01: tín hiệu sau bỏ DC và chuẩn hóa, trước phân đoạn.
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(t, x, lw=.7)
    ax.set(xlabel='Time (s)', ylabel='Normalized amplitude',
           title=f'A01. Input waveform | duration={len(x)/SR:.3f} s')
    savefig(fig, folder / 'A01_waveform.png', sample_note)

    # VẼ A02: chia khung VAD, phóng to từ đầu vùng nguyên âm.
    # VAD luôn dùng 25/10 ms; frame MFCC phía B dùng cấu hình đã chọn.
    vad_len = SEG_FRAME_MS * SR // 1000
    vad_hop = SEG_HOP_MS * SR // 1000
    start = d['s']
    stop = min(len(x), start + vad_len + 3 * vad_hop)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(t[start:stop] * 1000, x[start:stop], color='black', lw=.8)
    for j in range(4):
        left = start + j * vad_hop
        right = min(left + vad_len, len(x))
        if left >= stop:
            break
        ax.axvspan(left / SR * 1000, right / SR * 1000,
                   alpha=.16, color=COLORS[j], label=f'Frame {start // vad_hop + j + 1}')
        ax.axvline(left / SR * 1000, color=COLORS[j])
    ax.set(xlabel='Time in original file (ms)', ylabel='Amplitude',
           title=f'A02. VAD framing: {SEG_FRAME_MS} ms, hop {SEG_HOP_MS} ms')
    ax.legend(ncol=4)
    savefig(fig, folder / 'A02_framing.png', sample_note)

    # VẼ A03: năng lượng theo thời gian và histogram chọn ngưỡng Otsu.
    energy = d['seg']['E']
    threshold = d['seg']['T']
    energy_time = (np.arange(len(energy)) * vad_hop + vad_len / 2) / SR
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    axs[0].plot(energy_time, energy)
    axs[0].axhline(threshold, color='red', ls='--', label=f'T={threshold:.2f} dB')
    axs[0].set(xlabel='Time (s)', ylabel='10 log10(sum(x²)) (dB)',
               title='A03a. Short-time energy and threshold')
    axs[0].legend()
    axs[1].hist(energy, bins=100, color='steelblue')
    axs[1].axvline(threshold, color='red', ls='--', label='Otsu threshold')
    axs[1].set(xlabel='Log energy (dB)', ylabel='Frame count', title='A03b. Energy histogram')
    axs[1].legend()
    savefig(fig, folder / 'A03_energy_threshold.png', sample_note)

    # VẼ A04: mặt nạ trước/sau hậu xử lý và đoạn dài nhất được chọn.
    fig, axs = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for ax, key, title in zip(axs[:2], ('raw', 'mask'),
                             ('Threshold mask', 'After gap merging / short-run removal')):
        ax.step(energy_time, d['seg'][key].astype(int), where='mid')
        ax.set(ylim=(-.1, 1.2), yticks=[0, 1], ylabel='Speech', title=title)
    axs[2].plot(t, x, lw=.6)
    axs[2].axvspan(d['s'] / SR, d['e'] / SR, alpha=.25, color='orange')
    axs[2].set(xlabel='Time (s)', ylabel='Amplitude',
               title=f"Selected vowel: [{d['s']/SR:.3f}, {d['e']/SR:.3f}] s")
    fig.suptitle('A04. Segmentation: threshold -> cleanup -> longest speech interval')
    savefig(fig, folder / 'A04_segmentation.png',
            f'{sample_note} | merge interior silence <{MIN_SILENCE_MS} ms; '
            f'remove speech <{MIN_SPEECH_MS} ms')

    # VẼ A05: chia vùng nguyên âm thành ba phần, chỉ lấy phần giữa.
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(t, x, lw=.6, color='steelblue')
    boundaries = [d['s'], d['a'], d['b'], d['e']]
    for j, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        ax.axvspan(left / SR, right / SR, alpha=.25,
                   color='green' if j == 1 else 'orange',
                   label='Stable middle third' if j == 1 else ('Outer thirds' if j == 0 else None))
    for boundary in boundaries:
        ax.axvline(boundary / SR, color='black', ls='--', lw=.8)
    ax.set(xlabel='Time (s)', ylabel='Amplitude',
           title=f"A05. Stable region: [{d['a']/SR:.3f}, {d['b']/SR:.3f}] s | {len(M)} MFCC frames")
    ax.legend()
    savefig(fig, folder / 'A05_stable_region.png', sample_note)

    # VẼ B01: tiền nhấn mạnh và chia khung trong vùng ổn định đó.
    stable_time = (d['a'] + np.arange(len(d['y']))) / SR * 1000
    fig, axs = plt.subplots(2, 1, figsize=(11, 6))
    axs[0].plot(stable_time, d['y'], label='Before', lw=.8)
    axs[0].plot(stable_time, d['yp'], label='After', lw=.7, alpha=.7)
    status = 'disabled; curves overlap' if c.pre == 0 else 'enabled'
    axs[0].set(xlabel='Time in original file (ms)', ylabel='Amplitude',
               title=f'B01a. Pre-emphasis alpha={c.pre}: {status}')
    axs[0].legend()
    zoom = min(len(d['yp']), frame_len + 3 * hop)
    axs[1].plot(stable_time[:zoom], d['yp'][:zoom], lw=.8, color='black')
    for j in range(min(4, len(M))):
        left = (d['a'] + j * hop) / SR * 1000
        right = (d['a'] + j * hop + frame_len) / SR * 1000
        axs[1].axvspan(left, right, alpha=.16, color=COLORS[j], label=f'Frame {j+1}')
    axs[1].set(xlabel='Time in original file (ms)', ylabel='Amplitude',
               title=f'B01b. MFCC framing: {c.frame_ms} ms, hop {c.hop_ms} ms')
    axs[1].legend(ncol=4)
    savefig(fig, folder / 'B01_preemphasis_framing.png', sample_note)

    # VẼ B02: cửa sổ và tín hiệu trước/sau nhân cửa sổ một frame cố định.
    frame_time = np.arange(frame_len) / SR * 1000
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    axs[0].plot(frame_time, get_window(c.window, frame_len, fftbins=True))
    axs[0].set(xlabel='Time within frame (ms)', ylabel='Window weight', title=f'B02a. {c.window} window')
    axs[1].plot(frame_time, d['F'][frame_index], label='Frame', lw=.9)
    axs[1].plot(frame_time, d['W'][frame_index], label='Windowed frame', lw=.9)
    axs[1].set(xlabel='Time within frame (ms)', ylabel='Amplitude', title=f'B02b. Frame {frame_number}/{len(M)}')
    axs[1].legend()
    frame_note = f'{sample_note} | B02-B05 use the same frame #{frame_number} (1-based)'
    savefig(fig, folder / 'B02_window.png', frame_note)

    # VẼ B03: phổ FFT thật của frame đã chọn và ngân hàng bộ lọc Mel.
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    axs[0].plot(freq, d['P'][frame_index])
    axs[0].set(xlabel='Frequency (Hz)', ylabel='Power' if c.power == 2 else 'Magnitude',
               title=f'B03a. FFT size={c.n_fft} -> {len(freq)} one-sided bins')
    axs[1].plot(freq, d['bank'].T, lw=.8)
    axs[1].set(xlabel='Frequency (Hz)', ylabel='Filter weight', title=f'B03b. {c.n_mels} Mel filters')
    savefig(fig, folder / 'B03_fft_mel_filters.png', frame_note)

    # VẼ B04: nhân bộ lọc Mel, sau đó đổi sang thang log.
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    axs[0].plot(np.arange(c.n_mels), d['mel'][:, frame_index], '-o', ms=3)
    axs[0].set(xlabel='Mel filter index', ylabel='Mel energy', title='B04a. Mel = filter bank @ spectrum')
    axs[1].plot(np.arange(c.n_mels), d['log'][:, frame_index], '-o', ms=3)
    axs[1].set(xlabel='Mel filter index', ylabel='Log-Mel (dB)', title='B04b. Log-Mel spectrum')
    savefig(fig, folder / 'B04_mel_logmel.png', frame_note)

    # VẼ B05: đầu ra DCT-II, giữ 13 hệ số c0..c12 của cùng frame.
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(13), M[frame_index], color='steelblue')
    ax.set(xticks=range(13), xlabel='MFCC coefficient index', ylabel='Coefficient value',
           title=f'B05. DCT-II(log-Mel) -> MFCC13 of frame {frame_number}')
    savefig(fig, folder / 'B05_mfcc_frame.png', frame_note)

    # VẼ B06: mọi frame của file -> trung bình theo thời gian thành vector 13D.
    fig, axs = plt.subplots(2, 1, figsize=(11, 7))
    im = axs[0].imshow(M.T, aspect='auto', origin='lower', interpolation='nearest')
    fig.colorbar(im, ax=axs[0], label='MFCC value')
    axs[0].axvline(frame_index, color='red', ls='--', label=f'Example frame {frame_number}')
    axs[0].set(xlabel='Frame index (0-based)', ylabel='Coefficient c0..c12', title=f'B06a. {len(M)} frames x 13 coefficients')
    axs[0].legend(loc='upper right')
    axs[1].plot(range(13), M[frame_index], '-o', label='Selected frame')
    axs[1].plot(range(13), M.mean(axis=0), '-o', label=f'Mean of {len(M)} frames')
    axs[1].set(xticks=range(13), xlabel='MFCC coefficient index', ylabel='Coefficient value', title='B06b. One file -> one MFCC13 mean vector')
    axs[1].legend()
    savefig(fig, folder / 'B06_mfcc_file_mean.png', sample_note)

# ==================== CODE VẼ C: TOÀN BỘ TẬP TRAIN ====================
def plot_speaker_means(items, F, folder):
    """Mỗi chấm là trung bình một file/người; X là trung bình nguyên âm."""
    fig, axs = plt.subplots(2, 1, figsize=(11, 8))
    for i, v in enumerate(VOWELS):
        points = np.array([m.mean(axis=0) for m, (_, _, u) in zip(F, items) if u == v])

        # VẼ C02a: lấy c1, c2 để so sánh các người nói và nguyên âm.
        axs[0].scatter(points[:, 1], points[:, 2], color=COLORS[i], label=f'/{v}/', alpha=.55)
        axs[0].scatter(*points.mean(axis=0)[1:3], marker='X', s=160, color=COLORS[i], edgecolor='black', alpha=1, zorder=3)
    axs[0].set(xlabel='MFCC c1', ylabel='MFCC c2', title='C02a. File/speaker means; X = vowel mean')
    axs[0].legend(ncol=5)
    group = np.array([m.mean(axis=0) for m, (_, _, v) in zip(F, items) if v == 'a'])
    speakers = [s for _, s, v in items if v == 'a']

    # VẼ C02b: vector của từng người nói /a/, trước trung bình theo người.
    im = axs[1].imshow(group, aspect='auto', interpolation='nearest')
    fig.colorbar(im, ax=axs[1], label='MFCC value')
    axs[1].set(xticks=range(13), yticks=range(len(speakers)), yticklabels=speakers,
               xlabel='MFCC coefficient index', ylabel='Train speaker', title='C02b. Individual MFCC13 means for /a/')
    axs[1].tick_params(axis='y', labelsize=7)
    savefig(fig, folder / 'C02_speaker_means.png',
            f'Train: {len(items)} files / {len(set(s for _, s, _ in items))} speakers | Display: c1,c2; features: 13D')


def plot_kmeans_snapshots(X, history, vowel, k, axs):
    """Chiếu tâm 13D xuống c1,c2; gán cụm cũng phải dùng đủ 13D."""
    iterations = [0, len(history) // 2, len(history) - 1]
    cluster_colors = plt.get_cmap('tab10')
    for ax, iteration in zip(axs, iterations):
        centers, inertia = history[iteration]
        distances = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = distances.argmin(axis=1)

        # VẼ C05/C06: màu chỉ cụm trong một nguyên âm; X chỉ vị trí tâm.
        for cluster in range(k):
            points = X[labels == cluster]
            color = cluster_colors(cluster)
            ax.scatter(points[:, 1], points[:, 2], s=12, alpha=.45, color=color)
            ax.scatter(centers[cluster, 1], centers[cluster, 2], marker='X',
                       s=140, color=color, edgecolor='black', alpha=1, zorder=3, label=f'Cluster {cluster+1}')
        ax.set(xlabel='MFCC c1', ylabel='MFCC c2',
               title=f'/{vowel}/ | iteration {iteration}\nSSE (13D) = {inertia:.0f}')


def plot_elbow(models, by, folder):
    """Elbow trên Train: SSE sau hội tụ theo K=1..5, tính bằng đủ 13 chiều."""
    sse = []
    for vowel in VOWELS:
        X = by[vowel]
        values = []
        for k in KS:
            if k == 1:
                # Elbow K=1 phải dùng trung bình mọi FRAME để tối thiểu SSE.
                # Không lấy mẫu Mean phân loại: mẫu đó trung bình đều theo NGƯỜI.
                centers = X.mean(axis=0, keepdims=True)
            else:
                centers, labels = models[k]
                centers = centers[labels == vowel]
            distances_squared = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            values.append(float(distances_squared.min(axis=1).sum()))
        sse.append(values)
    sse = np.array(sse)

    # VẼ C08a: mỗi đường là SSE cuối cùng của một nguyên âm theo số cụm K.
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for i, vowel in enumerate(VOWELS):
        axs[0].plot(KS, sse[i], '-o', color=COLORS[i], label=f'/{vowel}/')
    axs[0].set(xticks=KS, xlabel='K clusters per vowel', ylabel='Final SSE (13D)',
               title='C08a. Elbow curves for individual vowels')
    axs[0].legend()
    axs[0].grid(alpha=.25)

    # VẼ C08b: cộng SSE của năm bài toán K-means riêng, không trộn nhãn.
    axs[1].plot(KS, sse.sum(axis=0), '-o', color='black')
    axs[1].set(xticks=KS, xlabel='K per vowel (5K total templates)', ylabel='Sum of final SSE (13D)',
               title='C08b. Total SSE across five vowels')
    axs[1].grid(alpha=.25)
    fig.suptitle('Elbow method: increasing K vs. remaining within-cluster error on Train')
    savefig(fig, folder / 'C08_elbow.png',
            f'Train only. K=1 uses the mean of all frames per vowel; K={KS[1]}..{KS[-1]} use the fitted K-means centers.')
    return sse


def plot_models(models, hist, by, items, F, folder):
    """K-means riêng từng nguyên âm trên mọi frame ổn định; tổng 5K tâm."""
    folder.mkdir(parents=True, exist_ok=True)
    train_note = (f'Train: {len(items)} files / {len(set(s for _, s, _ in items))} speakers. '
                  'Model: 13D. Scatter axes: original MFCC c1,c2 (no PCA).')
    for k, (C, lab) in models.items():

        # VẼ C01/C07: K=1 có đúng 5 vector trung bình; K>=2 có 5K tâm.
        fig, ax = plt.subplots(figsize=(11, 5))
        for i, v in enumerate(VOWELS):
            for j, row in enumerate(C[lab == v]):
                ax.plot(range(13), row, '-o', color=COLORS[i], alpha=.75, label=f'/{v}/' if j == 0 else None)
        title = 'C01. Five vowel mean vectors (equal weight per speaker)' if k == 1 else f'C07. K={k} per vowel -> {5*k} MFCC13 templates'
        ax.set(xticks=range(13), xlabel='MFCC coefficient index', ylabel='Coefficient value', title=title)
        ax.legend(ncol=5)
        filename = 'C01_five_mean_vectors.png' if k == 1 else f'C07_templates_K{k}.png'
        savefig(fig, folder / filename, train_note)

        # VẼ C03: toàn bộ frame Train của năm nguyên âm trên cùng hệ trục.
        fig, ax = plt.subplots(figsize=(11, 6))
        for i, v in enumerate(VOWELS):
            points = by[v]
            ax.scatter(points[:, 1], points[:, 2], s=10, alpha=.45, color=COLORS[i], label=f'/{v}/ ({len(points)} frames)')
            ax.scatter(C[lab == v, 1], C[lab == v, 2], marker='X', s=130, color=COLORS[i], edgecolor='black', alpha=1, zorder=3)
        center_label = 'speaker-weighted vowel means' if k == 1 else f'K={k} centers per vowel'
        ax.set(xlabel='MFCC c1', ylabel='MFCC c2', title=f'C03. Five vowels | X = {center_label}')
        ax.legend()
        savefig(fig, folder / f'C03_scatter_K{k}.png', train_note)
        if k == 1:
            continue

        # VẼ C04: SSE giảm theo vòng lặp, mỗi đường là một nguyên âm.
        fig, ax = plt.subplots(figsize=(10, 4))
        for i, (v, history) in enumerate(zip(VOWELS, hist[k])):
            ax.plot(range(len(history)), [step[1] for step in history], '-o',
                    ms=3, color=COLORS[i], label=f'/{v}/: {len(history)-1} updates')
        ax.set(xlabel='Iteration (0 = initialization)', ylabel='Inertia / SSE (13D)', title=f'C04. K-means convergence | K={k} per vowel')
        ax.legend()
        savefig(fig, folder / f'C04_inertia_K{k}.png', 'SSE uses all 13 coefficients; history of lowest-SSE run among 10 initializations.')

        # VẼ C05: chỉ /a/, ba thời điểm, cùng thang trục; dùng trên slide.
        fig, axs = plt.subplots(1, 3, figsize=(14, 4.5), sharex=True, sharey=True)
        plot_kmeans_snapshots(by['a'], hist[k][0], 'a', k, axs)
        axs[-1].legend(fontsize=8)
        fig.suptitle(f'C05. /a/: initialization -> intermediate -> convergence | K={k}')
        savefig(fig, folder / f'C05_kmeans_a_K{k}.png', train_note)

        # VẼ C06: bản đầy đủ cho báo cáo; mỗi hàng dùng cùng thang trục.
        fig, axs = plt.subplots(5, 3, figsize=(13, 16), sharex='row', sharey='row')
        for i, (v, history) in enumerate(zip(VOWELS, hist[k])):
            plot_kmeans_snapshots(by[v], history, v, k, axs[i])
        fig.suptitle(f'C06. Separate K-means per vowel | K={k} | cluster colors within each row')
        savefig(fig, folder / f'C06_kmeans_all_K{k}.png', train_note)

    plot_speaker_means(items, F, folder)

    # CODE VẼ ELBOW: khác C04 (vòng lặp); C08 thay đổi số cụm K.
    plot_elbow(models, by, folder)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', type=Path, default=DATA / 'NguyenAmHuanLuyen-16k')
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--baseline-only', action='store_true')
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    items = list_files(args.train)
    X = [load_wav(path) for path, _, _ in items]
    print('TRAIN', len(items), 'files', len(set(s for _, s, _ in items)), 'speakers', flush=True)
    rows = []
    configs = []
    model_arrays = {}
    best = None
    for name, c in ([('BASE', BASE)] if args.baseline_only else experiments()):
        F = [extract(x, c)[0] for x in X]
        models, hist, by = templates(items, F)

        # Gộp các mẫu vào MỘT file models.npz, không tạo 14 thư mục model.
        # Ví dụ B_frame20_hop10__C4: 20 vector 13D; __L4: 20 nhãn tương ứng.
        for k, (centers, labels) in models.items():
            model_arrays[f'{name}__C{k}'] = centers
            model_arrays[f'{name}__L{k}'] = labels
        accs = {k: 100 * np.mean([predict(*models[k],m)[0] == v
                                 for m, (_, _, v) in zip(F, items)]) for k in KS}
        for k in KS:
            rows.append(dict(config=name, K=k, N_MFCC=13, train_accuracy=accs[k]))
        configs.append(dict(name=name, config=asdict(c)))

        # Chọn theo Train fit, ưu tiên Mean rồi trung bình K2-5 khi hòa.
        score = (accs[1], np.mean([accs[k] for k in KS[1:]]))
        if best is None or score > best[0]:
            best = (score, name, c, models, hist, by, F)
        print(name, accs, flush=True)
    score, name, c, models, hist, by, F = best

    # Train chỉ xuất mẫu, cấu hình và một bảng khảo sát độ chính xác.
    np.savez_compressed(out / 'models.npz', **model_arrays)
    write_csv(out / 'train_accuracy.csv', rows)
    manifest = dict(configs=configs, selected=name, k_values=list(KS),
                    train_speakers=sorted(set(s for _, s, _ in items)),
                    train_files=len(items),
                    train_sha256=[hashlib.sha256(path.read_bytes()).hexdigest() for path, _, _ in items])
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    figure_folder = out / 'figures' / name / 'presentation'

    # CODE VẼ C: dùng toàn bộ Train với cấu hình đã chọn, riêng từng nguyên âm.
    # A, B, D được vẽ trong chaytest.py để cùng sử dụng một file Test.
    # Lịch sử K-means dùng để vẽ trực tiếp trong RAM, không xuất CSV trung gian.
    plot_models(models, hist, by, items, F, figure_folder)
    print('Selected using Train only:', name, score, flush=True)


if __name__ == '__main__':
    main()
