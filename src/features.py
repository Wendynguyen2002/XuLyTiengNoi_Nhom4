import numpy as np
from common import SR, load_wav, segment_speech, stable_region, frame_signal

FRAME_MS = 25
HOP_MS = 10
FRAME_LEN = int(SR * FRAME_MS / 1000)
HOP_LEN = int(SR * HOP_MS / 1000)


def fft_frames(seg, n_fft, normalize="l2", frame_len=FRAME_LEN, hop=HOP_LEN):
    if frame_len > n_fft:
        frame_len = n_fft
    frames = frame_signal(seg, frame_len, hop) * np.hamming(frame_len)
    S = np.abs(np.fft.rfft(frames, n=n_fft, axis=1))
    if normalize == "l2":
        S = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-12)
    return S


def vowel_fft_vector(path, n_fft, normalize="l2", frame_len=FRAME_LEN, hop=HOP_LEN):
    x, sr = load_wav(path)
    s, e = segment_speech(x, sr)
    a, b = stable_region(s, e)
    seg = x[a:b]
    if len(seg) < frame_len:
        c = (a + b) // 2
        seg = x[max(0, c - frame_len // 2): max(0, c - frame_len // 2) + frame_len]
    return fft_frames(seg, n_fft, normalize, frame_len, hop).mean(axis=0)