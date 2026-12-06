"""
TIỀN XỬ LÝ - Bước A của pipeline BT2: từ file .wav -> đoạn nguyên âm [s, e].

  A0: đọc danh sách file (train 28 người / test 14 người), nhãn lấy từ tên file
  A1  :chuẩn hoá biên độ về [-1, 1]
  A2  frame_signal chia khung 25 ms (400 mẫu), dịch 10 ms (160 mẫu)
  A3  short_time_energy  STE = sum x^2 mỗi khung, đổi sang dB   (Chapter 6, Lecture 6.2)
  A4  otsu_threshold     
  A5  segment_speech  

"""
import os
import glob
import numpy as np
import soundfile as sf

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vehinh


# CẤU HÌNH DỮ LIỆU

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "Dataset_vowels")
TRAIN_DIR = os.path.join(DATA_DIR, "NguyenAmHuanLuyen-16k")
TEST_DIR = os.path.join(DATA_DIR, "NguyenAmKiemThu-16k")
RESULTS_DIR = os.path.join(ROOT, "results")

VOWELS = ["a", "e", "i", "o", "u"]
SR = 16000

# Tham số phân đoạn
SEG_FRAME_MS = 25
SEG_HOP_MS = 10
MIN_SILENCE_MS = 300      # ràng buộc độ dài khoảng lặng tối thiểu 
MIN_SPEECH_MS = 60        # bỏ các đoạn "tiếng nói" quá ngắn (tiếng click, nhiễu xung)

# 2 file mẫu dùng để vẽ output từng bước (đường dẫn tính từ thư mục Dataset_vowels):
#   01MDA/a: file "sạch", Otsu ra ngay 1 đoạn
#   03MAB/u: file "khó", Otsu cắt ra 6 đoạn, hậu xử lý A5 gộp lại còn 1
MAU = ["NguyenAmHuanLuyen-16k/01MDA/a.wav", "NguyenAmHuanLuyen-16k/03MAB/u.wav"]


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p



# A0, A1. ĐỌC DỮ LIỆU

def list_vowel_files(split_dir):
    """A0: trả về list (path, speaker, vowel_label) - nhãn lấy từ tên file."""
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
    """A1: đọc .wav, đưa về 16 kHz mono, bỏ DC, chuẩn hoá biên độ."""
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



# A2, A3. CHIA KHUNG + NĂNG LƯỢNG NGẮN HẠN

def frame_signal(x, frame_len, hop):
    """A2: ma trận (số khung) x frame_len, các khung chồng nhau."""
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    n = 1 + (len(x) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def short_time_energy(x, sr=SR, frame_ms=SEG_FRAME_MS, hop_ms=SEG_HOP_MS, feature="ste"):
    """
    A3: hàm đặc trưng theo khung dùng để phân đoạn (Chapter 6, Lecture 6.2):
      feature="ste": Short-Time Energy  = sum x^2   (mặc định, nhóm chọn)
      feature="ma" : Magnitude Average  = sum |x|   (chỉ để đối chiếu)
    """
    fl = int(sr * frame_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    frames = frame_signal(x, fl, hop)
    if feature == "ma":
        ste = np.sum(np.abs(frames), axis=1)
    else:
        ste = np.sum(frames ** 2, axis=1)
    return ste, fl, hop



# A4. NGƯỠNG OTSU

def otsu_threshold(values, nbins=100):
    """A4: ngưỡng Otsu trên histogram (cực đại phương sai giữa 2 lớp lặng | tiếng nói)."""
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



# A5. HẬU XỬ LÝ + CHỌN ĐOẠN NGUYÊN ÂM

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


def segment_speech(x, sr=SR, return_details=False, feature="ste"):
    """
    A2 -> A5: trả về (start_sample, end_sample) của đoạn nguyên âm.
    return_details=True trả thêm log_ste, ngưỡng, ... để vehinh.py vẽ các bước.
    """
    ste, fl, hop = short_time_energy(x, sr, feature=feature)       # A2 + A3
    log_ste = 10 * np.log10(ste + 1e-10)
    thr = otsu_threshold(log_ste)                                   # A4
    is_speech = log_ste > thr
    mask_otsu = is_speech.copy()

    # A5.1 Gộp: khoảng lặng ngắn hơn 300 ms nằm giữa 2 đoạn tiếng nói -> tiếng nói
    min_sil = int(np.ceil(MIN_SILENCE_MS / SEG_HOP_MS))
    for s, e in _runs(~is_speech):
        if s > 0 and e < len(is_speech) and (e - s) < min_sil:
            is_speech[s:e] = True
    # A5.2 Bỏ đoạn tiếng nói quá ngắn
    min_sp = int(np.ceil(MIN_SPEECH_MS / SEG_HOP_MS))
    sp_runs = [r for r in _runs(is_speech) if (r[1] - r[0]) >= min_sp]
    if not sp_runs:                       # dự phòng: lấy toàn bộ tín hiệu
        sp_runs = [(0, len(is_speech))]
    # A5.3 Nguyên âm = đoạn tiếng nói dài nhất
    s, e = max(sp_runs, key=lambda r: r[1] - r[0])
    start = s * hop
    end = min(len(x), (e - 1) * hop + fl)
    if return_details:
        mask = np.zeros(len(is_speech), dtype=int)
        mask[s:e] = 1
        return start, end, dict(log_ste=log_ste, thr=thr, hop=hop, fl=fl, speech_runs=sp_runs,
                                mask_otsu=mask_otsu.astype(int), mask=mask)
    return start, end



# VẼ 2 MẪU MINH HOẠ QUÁ TRÌNH

def ten_mau(path):
    """'01MDA/a.wav (train)' cho tiêu đề hình."""
    tap = "train" if os.path.basename(os.path.dirname(os.path.dirname(path))) == os.path.basename(TRAIN_DIR) \
        else "test"
    return f"{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)} ({tap})"


def chay_buoc_A(items, mau=MAU, out_dir=None):
    """
    Chạy A1 -> A5 cho mọi file trong items. Trả về dict path -> (x, sr, s, e) cho bước B.
    Với 2 file mẫu: giữ lại số liệu trung gian từng bước rồi gọi vehinh vẽ A1..A5.
    """
    out_dir = ensure_dir(out_dir or os.path.join(RESULTS_DIR, "A_tienxuly"))
    mau_paths = [os.path.normcase(os.path.normpath(os.path.join(DATA_DIR, m))) for m in mau]
    ket_qua, ve, so_doan, dai = {}, [], [], []
    for path, _, _ in items:
        x, sr = load_wav(path)                                             # A1
        s, e, d = segment_speech(x, sr, return_details=True)               # A2 -> A5
        ket_qua[path] = (x, sr, s, e)
        so_doan.append(len(d["speech_runs"]))
        dai.append((e - s) / sr * 1000)
        if os.path.normcase(os.path.normpath(path)) in mau_paths:
            raw, _ = sf.read(path, dtype="float64")
            ve.append(dict(path=path, ten=ten_mau(path), sr=sr, raw=raw, x=x, s=s, e=e, n_khung=len(d["log_ste"]), **d))
    ve.sort(key=lambda m: mau_paths.index(os.path.normcase(os.path.normpath(m["path"]))))

    vehinh.ve_A1_waveform(ve, os.path.join(out_dir, "A1_waveform.png"))
    vehinh.ve_A2_chia_khung(ve, os.path.join(out_dir, "A2_chia_khung.png"))
    vehinh.ve_A3_ste(ve, os.path.join(out_dir, "A3_STE.png"))
    vehinh.ve_A4_otsu(ve, os.path.join(out_dir, "A4_nguong_otsu.png"))
    vehinh.ve_A5_doan(ve, os.path.join(out_dir, "A5_doan_nguyen_am.png"))
    for m in ve:                                                           # 4 ô / file như hình slide
        tag = m["ten"].split(" ")[0].replace("/", "_").replace(".wav", "")
        vehinh.ve_A_tong_hop(m, os.path.join(out_dir, f"A_tong_hop_{tag}.png"))
    print(f"[Bước A] {len(items)} file: {sum(n == 1 for n in so_doan)} file còn đúng 1 đoạn tiếng nói; "
          f"nguyên âm dài {min(dai):.0f}-{max(dai):.0f} ms (TB {np.mean(dai):.0f} ms). Hình: {out_dir}")
    return ket_qua


if __name__ == "__main__":
    chay_buoc_A(list_vowel_files(TRAIN_DIR) + list_vowel_files(TEST_DIR))
