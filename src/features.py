"""
Trích xuất đặc trưng phổ cho từng khung trong vùng ổn định của nguyên âm.
- FFT  (BT1): phổ biên độ |X(k)| của khung (cửa sổ Hamming), chuẩn hoá L2.
- MFCC (BT2, BT3, BT4): librosa.feature.mfcc (+ delta, delta-delta nếu cần).
"""
import numpy as np
import librosa
from common import (SR, load_wav, segment_speech, stable_region, frame_signal)

# Phân khung cho đặc trưng
FRAME_MS = 25          # độ dài khung 25 ms = 400 mẫu
HOP_MS = 10            # độ dịch khung 10 ms = 160 mẫu
FRAME_LEN = int(SR * FRAME_MS / 1000)
HOP_LEN = int(SR * HOP_MS / 1000)


# ----------------------------------------------------------------------------
# FFT
# ----------------------------------------------------------------------------
def fft_frames(seg, n_fft, normalize="l2", frame_len=FRAME_LEN, hop=HOP_LEN):
    """
    Ma trận M x (n_fft/2+1): phổ biên độ của M khung.
    Phổ của tín hiệu thực đối xứng nên chỉ giữ n_fft/2+1 điểm (0 .. Fs/2):
    khoảng cách Euclidean trên nửa phổ tương đương (tỉ lệ) với trên toàn bộ N_FFT điểm.
    """
    if frame_len > n_fft:
        frame_len = n_fft
    frames = frame_signal(seg, frame_len, hop) * np.hamming(frame_len)
    S = np.abs(np.fft.rfft(frames, n=n_fft, axis=1))       # thư viện numpy.fft
    if normalize == "l2":                                    # bỏ ảnh hưởng độ to
        S = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-12)
    return S


def vowel_fft_vector(path, n_fft, normalize="l2", frame_len=FRAME_LEN, hop=HOP_LEN):
    """Vector đặc trưng FFT của 1 file = trung bình M vector FFT trong vùng ổn định."""
    x, sr = load_wav(path)
    s, e = segment_speech(x, sr)
    a, b = stable_region(s, e)
    seg = x[a:b]
    if len(seg) < frame_len:                                 # vùng quá ngắn -> lấy 1 khung ở giữa
        c = (a + b) // 2
        seg = x[max(0, c - frame_len // 2): max(0, c - frame_len // 2) + frame_len]
    return fft_frames(seg, n_fft, normalize, frame_len, hop).mean(axis=0)


# ----------------------------------------------------------------------------
# MFCC
# ----------------------------------------------------------------------------
def mfcc_matrix(y, n_mfcc=13, order=0):
    """
    MFCC của tín hiệu y: trả về T x D, D = n_mfcc*(order+1).
    order = 0: 13 hệ số tĩnh; 1: + delta (26); 2: + delta + delta-delta (39).
    """
    M = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=n_mfcc, n_fft=512,
                             win_length=FRAME_LEN, hop_length=HOP_LEN,
                             window="hamming", n_mels=40, center=False)
    feats = [M]
    if order >= 1:
        w = min(9, M.shape[1] if M.shape[1] % 2 == 1 else M.shape[1] - 1)
        w = max(w, 3)
        feats.append(librosa.feature.delta(M, order=1, width=w, mode="nearest"))
        if order >= 2:
            feats.append(librosa.feature.delta(M, order=2, width=w, mode="nearest"))
    return np.concatenate(feats, axis=0).T


def vowel_mfcc_frames(path, n_mfcc=13):
    """Các vector MFCC (M x 13) của M khung trong vùng ổn định của nguyên âm."""
    x, sr = load_wav(path)
    s, e = segment_speech(x, sr)
    a, b = stable_region(s, e)
    seg = x[a:b]
    if len(seg) < FRAME_LEN + 2 * HOP_LEN:
        c = (a + b) // 2
        L = FRAME_LEN + 2 * HOP_LEN
        seg = x[max(0, c - L // 2): max(0, c - L // 2) + L]
    return mfcc_matrix(seg, n_mfcc)


def vowel_mfcc_sequence(path, order=2, n_mfcc=13, margin_ms=0):
    """Chuỗi MFCC (T x D) của TOÀN BỘ đoạn nguyên âm (dùng cho HMM - BT3)."""
    x, sr = load_wav(path)
    s, e = segment_speech(x, sr)
    m = int(SR * margin_ms / 1000)
    s, e = max(0, s - m), min(len(x), e + m)
    return mfcc_matrix(x[s:e], n_mfcc, order)
