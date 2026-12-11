"""BT4 — BƯỚC 1, 2: Train, chọn mô hình bằng 4-fold CV theo người nói, re-train GMM-HMM.
A: Tiền xử lý | B: MFCC39 | C: GMM-HMM | D: Đánh giá và lưu kết quả.
Theo TLTK: MFCC = tiền nhấn mạnh → cửa sổ Hamming → DFT → Mel → log → DCT k=1..12 + năng lượng E,
+Δ, +ΔΔ = 39 (Slide HMM tr. 8; Hòa 2017 tr. 7). Huấn luyện: khởi tạo → giải mã Viterbi tìm chuỗi
trạng thái tối ưu → ước tính tham số → tái ước tính Baum–Welch đến hội tụ (Slide HMM tr. 12, 15; Hòa_Hình 3).
Các hàm VẼ HÌNH được đánh dấu riêng. Không đọc Test khi import.
Nguồn: Chapter 6; CITA 2021 §3.1; CMU 16–49; CITA 2017 §2.2, 2.3, 4.2, 4.3.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import argparse, csv, json, time, hashlib, re, unicodedata
from dataclasses import dataclass, replace, asdict
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
from scipy.signal import get_window
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


# ============================================================================
# 0. CẤU HÌNH CHUNG — tham số cố định và khảo sát
# ============================================================================
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'Dataset_words'
OUT=ROOT/'results_bt4'
SEED=2026
SR=16000
@dataclass(frozen=True)
class Config:
    frame_ms:int=25
    hop_ms:int=10
    pre:float=.97          # Slide HMM tr. 8: khối Tiền nhấn mạnh y(n) = x(n) − a·x(n−1)
    window:str='hamming'   # Chapter 6 tr. 53: Hamming/Hann giảm rò phổ; cố định, không khảo sát
    n_fft:int=512
    n_mels:int=40
    power:int=2
    margin_ms:int=50
    min_speech_ms:int=60
    energy:str='log_energy'   # Slide HMM tr. 8, Hòa tr. 7: 12 cepstrum (k = 1..12) + năng lượng E
    norm:str='none'
BASE=Config()


# ============================================================================
# 0.1 — DANH SÁCH CẤU HÌNH ĐẶC TRƯNG (chỉ chạy khi có --survey)
# Mỗi cấu hình đổi 1 bước so với BASE; MFCC39 và cửa sổ Hamming giữ nguyên.
# ============================================================================
def experiments():
    yield 'BASE',BASE
    for f in (20,25,30):
        for h in (10,20):
            if (f,h)!=(25,10):
                yield f'B_frame{f}_hop{h}',replace(BASE,frame_ms=f,hop_ms=h)
    yield 'B_no_preemphasis',replace(BASE,pre=0.)
    for n in (1024,2048):
        yield f'B_fft{n}',replace(BASE,n_fft=n)
    for n in (26,64):
        yield f'B_mel{n}',replace(BASE,n_mels=n)
    yield 'B_magnitude_CITA',replace(BASE,power=1)
    yield 'A_margin100',replace(BASE,margin_ms=100)
    yield 'A_keep_short',replace(BASE,min_speech_ms=0)
    yield 'B_energy_c0',replace(BASE,energy='c0')
    yield 'B_zscore',replace(BASE,norm='train_zscore')


# ============================================================================
# A1a — Đọc nhãn
# TextLabels: mã VC001–VC052.
# ============================================================================
def load_labels(path):
    lab={}
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            code,word=line.split('\t',1)
            lab[code.strip()]=word.strip()
    if set(lab)!={f'VC{i:03}' for i in range(1,53)} or len(set(lab.values()))!=52:
        raise ValueError('TextLabels phải đủ 52 mã/nhãn')
    return lab


# ============================================================================
# A1b — Liệt kê WAV
# Kiểm tra tên file, nhãn và số lượng Train.
# ============================================================================
def list_files(root,lab,train=False):
    items=[]
    seen=set()
    for p in sorted(Path(root).rglob('*')):
        if p.suffix.lower()!='.wav':
            continue
        m=re.fullmatch(r'([A-Za-z]+)[_-]?(\d{1,3})',p.stem)
        if not m:
            raise ValueError(f'Tên WAV không hợp lệ: {p}')
        sp=m[1].upper()
        code=f'VC{int(m[2]):03}'
        if code not in lab or (sp,code) in seen:
            raise ValueError(f'Nhãn lạ/trùng: {p}')
        seen.add((sp,code))
        items.append((p,sp,code))
    if not items:
        raise ValueError(f'Không tìm thấy WAV: {root}')
    if train and (len(items)!=1040 or {s for _,s,_ in items}!=set('ABCDEFGHIJKLMNOPQRST')):
        raise ValueError('Train cần đủ A–T ×52 WAV')
    return items


# ============================================================================
# A1c — Đọc và chuẩn hóa WAV
# Mono, 16 kHz, DC removal, peak normalization.
# ============================================================================
def load_wav(p):
    x,sr=sf.read(p,dtype='float64')
    x=x.mean(1) if x.ndim>1 else x
    if not len(x) or not np.isfinite(x).all():
        raise ValueError(f'WAV lỗi: {p}')
    if sr!=SR:
        x=librosa.resample(x,orig_sr=sr,target_sr=SR)
    x=x-x.mean()
    peak=np.max(np.abs(x))
    if peak<1e-12:
        raise ValueError(f'WAV im lặng hoàn toàn: {p}')
    return x/(peak+1e-12)


# ============================================================================
# A2 — Phân khung
# ============================================================================
def frames(x,n,h):
    if len(x)<n:
        x=np.pad(x,(0,n-len(x)))
    return np.lib.stride_tricks.sliding_window_view(x,n)[::h].copy()


# ============================================================================
# A3 — Tìm các đoạn liên tiếp
# Hàm hỗ trợ hậu xử lý mask Speech/Silence.
# ============================================================================
def runs(mask):
    a=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))==1)
    b=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))==-1)
    return list(zip(a,b))


# ============================================================================
# A4–A5 — Phân đoạn toàn bộ từ
# STE → Log-STE → Otsu → gộp Silence, lọc Speech, nới biên. Chapter 6.
# ============================================================================
def segment(x,c):
    # BƯỚC 1a–d: STE 25/10 ms, log, Otsu, gộp 300 ms; giữ toàn từ.
    # A4a — STE và Log-STE trên frame 25 ms, hop 10 ms.
    E=10*np.log10((frames(x,400,160)**2).sum(1)+1e-10)
    # A4b — Histogram 100 bins và tìm ngưỡng Otsu.
    hist,edges=np.histogram(E,bins=100)
    centers=(edges[:-1]+edges[1:])/2
    w=hist/hist.sum()
    w0=np.cumsum(w)
    w1=1-w0
    mu=np.cumsum(w*centers)
    ok=(w0>1e-12)&(w1>1e-12)
    score=np.full(len(w),-np.inf)
    score[ok]=(mu[-1]*w0[ok]-mu[ok])**2/(w0[ok]*w1[ok])
    thr=float(centers[np.argmax(score)]) if ok.any() else float(E.min()-1e-6)
    # A4c — Phân loại Speech/Silence theo ngưỡng.
    raw=E>thr
    mask=raw.copy()
    # A5a — Gộp khoảng lặng nội bộ dưới 300 ms.
    for a,b in runs(~mask):
        if a>0 and b<len(mask) and b-a<30:
            mask[a:b]=True
    # A5b — Loại Speech ngắn và fallback nếu không còn vùng.
    rr=[(a,b) for a,b in runs(mask) if (b-a)*10>=c.min_speech_ms]
    fallback=not bool(rr)
    if fallback:
        rr=[(0,len(mask))]
    # A5c — Lấy từ biên Speech đầu đến cuối, cộng margin.
    m=c.margin_ms*16
    s=max(0,int(rr[0][0])*160-m)
    e=min(len(x),(int(rr[-1][1])-1)*160+400+m)
    return s,e,dict(E=E,thr=thr,raw=raw,runs=rr,fallback=fallback)


# ============================================================================
# B1–B12 — TRÍCH CHUỖI MFCC39
# Bước 2a/b. Không lấy 1/3 giữa, không mean theo thời gian.
# ============================================================================
def extract(x,c,detail=False):
    # B1 — Lấy toàn bộ vùng từ và pre-emphasis.
    s,e,d=segment(x,c)
    y=x[s:e].copy()
    yp=y.copy()
    yp[1:]=y[1:]-c.pre*y[:-1]
    # BƯỚC 2a/b: giữ chuỗi; frame thực cố định độc lập với FFT padding.
    # B2 — Framing; B3 — Windowing.
    n=c.frame_ms*16
    h=c.hop_ms*16
    F=frames(yp,n,h)
    W=F*get_window(c.window,n,fftbins=True)
    # B4 — FFT và phổ Magnitude/Power.
    P=np.abs(np.fft.rfft(W,n=c.n_fft,axis=1))**c.power
    # B5 — Mel filter bank.
    bank=librosa.filters.mel(sr=SR,n_fft=c.n_fft,n_mels=c.n_mels)
    mel=bank@P.T
    # B6 — Log-Mel.
    log=librosa.power_to_db(mel,ref=1.,top_db=80) if c.power==2 else librosa.amplitude_to_db(mel,ref=1.,top_db=80)
    # B7–B8 — DCT, 13 hệ số tĩnh.
    M=librosa.feature.mfcc(S=log,n_mfcc=13,dct_type=2,norm='ortho')
    if c.energy=='log_energy':
        M[0]=10*np.log10((F**2).sum(1)+1e-10) # 12 c1..c12 + log energy
    # width=9, nearest padding: bảo toàn chiều dài chuỗi kể cả đoạn ngắn.
    # B9–B12 — Delta, Acceleration, ghép MFCC39.
    delta=librosa.feature.delta(M,width=9,order=1,mode='nearest')
    acc=librosa.feature.delta(M,width=9,order=2,mode='nearest')
    X=np.concatenate([M,delta,acc],axis=0).T
    if X.shape[1]!=39 or not np.isfinite(X).all():
        raise ValueError('MFCC39 không hợp lệ')
    return X,dict(s=s,e=e,seg=d,y=y,yp=yp,F=F,W=W,P=P,bank=bank,mel=mel,log=log) if detail else dict(s=s,e=e,fallback=d['fallback'])


# ============================================================================
# B12 — Trích đặc trưng cho toàn bộ WAV
# Mỗi file giữ ma trận T × 39.
# ============================================================================
def config_features(items,waves,c):
    F={}
    meta=[]
    for p,s,k in items:
        X,d=extract(waves[p],c)
        F[p]=X
        meta.append(dict(file=str(p.name),speaker=s,code=k,frames=len(X),**d))
    return F,meta


# ============================================================================
# B13 — Chuẩn hóa đặc trưng
# Chỉ fit thống kê trên Train, không fit Validation/Test.
# ============================================================================
def normalize(F,items,c):
    # Fit only inner Train, or all Train after choosing. Never fit on Validation/Test.
    if c.norm=='train_zscore':
        X=np.concatenate([F[p] for p,_,_ in items])
        mu=X.mean(0)
        sd=np.maximum(X.std(0),1e-6)
    else:
        mu=np.zeros(39)
        sd=np.ones(39)
    return {p:(x-mu)/sd for p,x in F.items()},mu,sd


# ============================================================================
# C1 — Ước lượng âm vị và số state
# Số state = max(3, s × số âm vị ước lượng).
# ============================================================================
TONE=set('\u0300\u0301\u0303\u0309\u0323')
INITIALS='ngh ng gh nh ch tr th ph kh gi qu b c d đ g h k l m n p r s t v x'.split()
FINALS='ng nh ch c m n p t'.split()
DIPHTHONGS='iê yê ia uô ua ươ ưa'.split()
VOWELS=set('aăâeêioôơuưy')
def count_phonemes(word):
    # Kế thừa cách ước lượng của BT4 cũ, không phải phiên âm IPA chuẩn.
    txt=unicodedata.normalize('NFC',''.join(c for c in unicodedata.normalize('NFD',word.lower()) if c not in TONE))
    total=0
    for syl in txt.split():
        n=0
        for ini in INITIALS:
            if syl.startswith(ini) and len(syl)>len(ini):
                syl=syl[len(ini):]
                n+=1
                break
        for fin in FINALS:
            if syl.endswith(fin) and len(syl)>len(fin):
                syl=syl[:-len(fin)]
                n+=1
                break
        nv=sum(c in VOWELS for c in syl)-int(any(dp in syl for dp in DIPHTHONGS))
        total+=n+max(nv,1)
    return total


# ============================================================================
# C2 — Forward trong huấn luyện
# Tổng xác suất mọi đường đi hợp lệ.
# ============================================================================
@njit(cache=True)
def forward(logb, lens, stay, nxt):
    T,S=logb.shape
    a=np.full((T,S),-np.inf)
    ll=0.
    off=0
    for L in lens:
        a[off,0]=logb[off,0]
        for t in range(off+1,off+L):
            a[t,0]=a[t-1,0]+stay[0]+logb[t,0]
            for j in range(1,S):
                a[t,j]=np.logaddexp(a[t-1,j]+stay[j],a[t-1,j-1]+nxt[j-1])+logb[t,j]
        z=-np.inf
        for j in range(S):
            z=np.logaddexp(z,a[off+L-1,j])
        ll+=z
        off+=L
    return a,ll


# ============================================================================
# C3 — Backward và posterior (E-step)
# Tính trách nhiệm state và thống kê chuyển state.
# ============================================================================
@njit(cache=True)
def posterior(logb,lens,stay,nxt,a):
    T,S=logb.shape
    b=np.full((T,S),-np.inf)
    gamma=np.zeros((T,S))
    st=np.zeros(S)
    nx=np.zeros(S-1)
    off=0
    for L in lens:
        end=off+L-1
        b[end,:]=0.
        for t in range(end-1,off-1,-1):
            b[t,S-1]=stay[S-1]+logb[t+1,S-1]+b[t+1,S-1]
            for j in range(S-2,-1,-1):
                b[t,j]=np.logaddexp(stay[j]+logb[t+1,j]+b[t+1,j],nxt[j]+logb[t+1,j+1]+b[t+1,j+1])
        z=-np.inf
        for j in range(S):
            z=np.logaddexp(z,a[end,j])
        for t in range(off,end+1):
            for j in range(S):
                gamma[t,j]=np.exp(a[t,j]+b[t,j]-z)
        for t in range(off,end):
            for j in range(S):
                st[j]+=np.exp(a[t,j]+stay[j]+logb[t+1,j]+b[t+1,j]-z)
            for j in range(S-1):
                nx[j]+=np.exp(a[t,j]+nxt[j]+logb[t+1,j+1]+b[t+1,j+1]-z)
        off+=L
    return gamma,st,nx


# ============================================================================
# D1a — Forward scoring
# Dùng khi đánh giá Validation, Train và Test.
# ============================================================================
@njit(cache=True)
def scores(logb,lens,stay,nxt):
    S=logb.shape[1]
    ans=np.empty(len(lens))
    off=0
    for i in range(len(lens)):
        L=lens[i]
        a=np.full(S,-np.inf)
        a[0]=logb[off,0]
        for t in range(off+1,off+L):
            for j in range(S-1,0,-1):
                a[j]=np.logaddexp(a[j]+stay[j],a[j-1]+nxt[j-1])+logb[t,j]
            a[0]+=stay[0]+logb[t,0]
        z=-np.inf
        for j in range(S):
            z=np.logaddexp(z,a[j])
        ans[i]=z
        off+=L
    return ans


# ============================================================================
# D1b — Viterbi decoding
# Tìm chuỗi state có xác suất lớn nhất.
# ============================================================================
@njit(cache=True)
def viterbi(logb,stay,nxt):
    T,S=logb.shape
    a=np.full((T,S),-np.inf)
    back=np.zeros((T,S),np.int64)
    a[0,0]=logb[0,0]
    for t in range(1,T):
        a[t,0]=a[t-1,0]+stay[0]+logb[t,0]
        for j in range(1,S):
            u=a[t-1,j]+stay[j]
            v=a[t-1,j-1]+nxt[j-1]
            back[t,j]=j if u>=v else j-1
            a[t,j]=max(u,v)+logb[t,j]
    path=np.zeros(T,np.int64)
    path[-1]=np.argmax(a[-1])
    val=a[-1,path[-1]]
    for t in range(T-1,0,-1):
        path[t-1]=back[t,path[t]]
    return val,path


# ============================================================================
# C3b — Viterbi kết thúc ở trạng thái cuối
# Dùng ở bước khởi tạo: gán mỗi khung cho đúng 1 trạng thái, đi qua đủ S trạng thái.
# ============================================================================
@njit(cache=True)
def viterbi_last(logb,stay,nxt):
    T,S=logb.shape
    a=np.full((T,S),-np.inf)
    back=np.zeros((T,S),np.int64)
    a[0,0]=logb[0,0]
    for t in range(1,T):
        a[t,0]=a[t-1,0]+stay[0]+logb[t,0]
        for j in range(1,S):
            u=a[t-1,j]+stay[j]
            v=a[t-1,j-1]+nxt[j-1]
            back[t,j]=j if u>=v else j-1
            a[t,j]=max(u,v)+logb[t,j]
    path=np.zeros(T,np.int64)
    path[-1]=S-1
    for t in range(T-1,0,-1):
        path[t-1]=back[t,path[t]]
    return a[-1,S-1],path


# ============================================================================
# C4 — Mô hình GMM-HMM
# Mean, diagonal covariance, weight, transition; dùng chung Train/Test.
# ============================================================================
class Model:
    def __init__(self,means,covars,weights,pstay):
        self.means=np.asarray(means)
        self.covars=np.asarray(covars)
        self.weights=np.asarray(weights)
        self.pstay=np.asarray(pstay)
        self.history=[]
        self.init_history=[]
        self.snapshots=[]
        self.status='initialized'
        self.validate()
    def validate(self):
        for a in (self.means,self.covars,self.weights,self.pstay):
            if not np.isfinite(a).all():
                raise ValueError('NaN/Inf HMM')
        if self.means.shape!=self.covars.shape or self.weights.shape!=self.means.shape[:2] or self.pstay.shape!=(len(self.means),):
            raise ValueError('HMM shape')
        if (self.covars<=0).any() or (self.weights<=0).any() or not np.allclose(self.weights.sum(1),1):
            raise ValueError('Invalid Gaussian')
        if (self.pstay[:-1]<=0).any() or (self.pstay[:-1]>=1).any() or self.pstay[-1]!=1:
            raise ValueError('Invalid transitions')
    def transition(self):
        return np.log(self.pstay),np.log1p(-self.pstay[:-1])
    def emission(self,X):
        S,M,D=self.means.shape
        mu=self.means.reshape(-1,D)
        v=self.covars.reshape(-1,D)
        # Mahalanobis diagonal, direct difference to avoid cancellation.
        z=np.empty((len(X),S*M))
        for j in range(S*M):
            z[:,j]=-.5*(D*np.log(2*np.pi)+np.log(v[j]).sum()+((X-mu[j])**2/v[j]).sum(1))
        z=z.reshape(len(X),S,M)+np.log(self.weights)[None,:,:]
        return logsumexp(z,axis=2),z
    def score_many(self,X,lens):
        # Bài toán đánh giá (Forward), không dùng Viterbi để chọn từ.
        b,_=self.emission(X)
        return scores(b,lens,*self.transition())
    def decode(self,X):
        b,_=self.emission(X)
        return viterbi(b,*self.transition())
    def snap(self,i):
        self.snapshots.append(dict(iter=i,means=self.means.copy(),covars=self.covars.copy(),weights=self.weights.copy(),pstay=self.pstay.copy()))


# ============================================================================
# C5 — Khởi tạo và huấn luyện Baum-Welch EM
# Flat-start, K-means, E/M-step, điều kiện dừng và snapshot.
# ============================================================================
def viterbi_init(model,seqs,X,lens,floor,max_iter=20):
    """C5a' — Bước 'Tìm chuỗi trạng thái tối ưu' (bài toán giải mã) + 'Ước tính tham số' (Slide HMM tr. 15).
    Lặp: Viterbi gán khung → trạng thái; ước tính lại Gaussian và xác suất chuyển từ phép gán cứng;
    dừng khi phép gán không đổi."""
    S,M,D=model.means.shape
    offs=np.r_[0,np.cumsum(lens)]
    prev=None
    scores_hist=[]
    for it in range(max_iter):
        b,z=model.emission(X)
        stay,nxt=model.transition()
        paths=[]
        tot=0.
        for i in range(len(lens)):
            v,q=viterbi_last(b[offs[i]:offs[i+1]],stay,nxt)
            tot+=v
            paths.append(q)
        scores_hist.append(float(tot))
        Q=np.concatenate(paths)
        if prev is not None and np.array_equal(Q,prev):
            break
        prev=Q
        mu=model.means.copy()
        cv=model.covars.copy()
        ww=model.weights.copy()
        for j in range(S):
            idx=np.flatnonzero(Q==j)
            if len(idx)<M:
                continue
            Xj=X[idx]
            comp=np.argmax(z[idx,j,:],axis=1) if M>1 else np.zeros(len(idx),int)
            for m in range(M):
                sub=Xj[comp==m]
                if len(sub)<2:
                    continue
                mu[j,m]=sub.mean(0)
                cv[j,m]=np.maximum(sub.var(0),floor)
            cnt=np.array([max(np.sum(comp==m),1) for m in range(M)],float)
            ww[j]=cnt/cnt.sum()
        pp=model.pstay.copy()
        for j in range(S-1):
            st=sum(int(np.sum((q[:-1]==j)&(q[1:]==j))) for q in paths)
            nx=sum(int(np.sum((q[:-1]==j)&(q[1:]==j+1))) for q in paths)
            if st+nx>0:
                pp[j]=np.clip(st/(st+nx),1e-3,1-1e-3)
        model.means,model.covars,model.weights,model.pstay=mu,cv,ww,pp
        model.validate()
    model.init_history=scores_hist
    return model


def fit(seqs,S,M,seed=42,max_iter=60,tol=.001,trace=False,init_iter=20):
    # Khởi tạo mô hình (flat-start): chia đều mỗi chuỗi theo thời gian, K-means trong từng state.
    if min(map(len,seqs))<S:
        raise ValueError(f'Chuỗi ngắn hơn {S} states')
    X=np.concatenate(seqs)
    lens=np.array(list(map(len,seqs)),dtype=np.int64)
    D=X.shape[1]
    floor=np.maximum(.01*X.var(0),1e-3)
    means=np.empty((S,M,D))
    cov=np.empty_like(means)
    w=np.empty((S,M))
    # C5a — Khởi tạo Gaussian trong từng state.
    for s in range(S):
        block=np.concatenate([np.array_split(q,S)[s] for q in seqs])
        if len(block)<M:
            raise ValueError('Không đủ frame khởi tạo mixture')
        labels=KMeans(n_clusters=M,n_init=3,random_state=seed).fit_predict(block) if M>1 else np.zeros(len(block),int)
        for m in range(M):
            sub=block[labels==m]
            if len(sub)==0:
                raise ValueError('Cụm khởi tạo rỗng')
            means[s,m]=sub.mean(0)
            cov[s,m]=np.maximum(sub.var(0),floor)
            w[s,m]=len(sub)/len(block)
    p=np.full(S,.5)
    p[-1]=1.
    model=Model(means,cov,w,p)
    # Tìm chuỗi trạng thái tối ưu bằng Viterbi + ước tính tham số, lặp đến khi phép gán ổn định.
    if init_iter>0:
        viterbi_init(model,seqs,X,lens,floor,init_iter)
    # Tái ước tính mô hình: Baum–Welch (E-step forward/backward, M-step) đến khi hội tụ.
    b,z=model.emission(X)
    a,ll=forward(b,lens,*model.transition())
    model.history=[float(ll)]
    if trace:
        model.snap(0)
    # BƯỚC 2c: E-step (forward/backward) và M-step (weighted mean/variance/transition).
    for i in range(1,max_iter+1):
        # C5b — E-step: tính posterior và trách nhiệm mixture.
        g,st,nx=posterior(b,lens,*model.transition(),a)
        r=(g[:,:,None]*np.exp(z-b[:,:,None])).reshape(len(X),S*M)
        # C5c — M-step: cập nhật mean, variance, weight, transition.
        mass=r.sum(0)
        active=mass>1e-10
        safe=np.maximum(mass,1e-10)
        mu=model.means.reshape(-1,D).copy()
        vv=model.covars.reshape(-1,D).copy()
        newmu=(r.T@X)/safe[:,None]
        mu[active]=newmu[active]
        newv=(r.T@(X*X))/safe[:,None]-mu**2
        vv[active]=np.maximum(newv[active],floor)
        ww=np.maximum(mass.reshape(S,M),1e-10)
        ww/=ww.sum(1,keepdims=True)
        pp=model.pstay.copy()
        den=st[:-1]+nx
        ix=den>1e-10
        pp[:-1][ix]=np.clip(st[:-1][ix]/den[ix],1e-8,1-1e-8)
        candidate=Model(mu.reshape(S,M,D),vv.reshape(S,M,D),ww,pp)
        # C5d — Đánh giá log-likelihood và điều kiện dừng.
        nb,nz=candidate.emission(X)
        na,nll=forward(nb,lens,*candidate.transition())
        if not np.isfinite(nll):
            raise ValueError('EM log-likelihood nonfinite')
        if nll<ll-1e-5:
            raise ValueError(f'EM giảm log-likelihood: {ll} -> {nll}')
        model.means,model.covars,model.weights,model.pstay=candidate.means,candidate.covars,candidate.weights,candidate.pstay
        model.history.append(float(nll))
        change=nll-ll
        b,z,a,ll=nb,nz,na,nll
        if trace and i in (1,5,10,20,40,60):
            model.snap(i)
        if change<tol:
            model.status='converged'
            break
    else:
        model.status='max_iter'
    if trace and model.snapshots[-1]['iter']!=len(model.history)-1:
        model.snap(len(model.history)-1)
    model.validate()
    return model


# ============================================================================
# C6 — Huấn luyện 52 HMM
# Mỗi từ một HMM; retry không đổi nStates/nMixes.
# ============================================================================
def train_all(items,F,lab,s,m,max_iter,trace=False):
    models={}
    diag=[]
    for k in sorted(lab):
        S=max(3,s*count_phonemes(lab[k]))
        seq=[F[p] for p,_,u in items if u==k]
        error=None
        for attempt in range(2):
            try:
                model=fit(seq,S,m,seed=42+1000*attempt,max_iter=max_iter,trace=trace)
                break
            except ValueError as e:
                error=e
                print(f'WARNING {k} s={S} m={m} retry={attempt}: {e}',flush=True)
        else:
            raise ValueError(f'{k}: {error}')
        assert model.means.shape==(S,m,39)
        models[k]=model
        diag.append(dict(code=k,word=lab[k],states=S,mixes=m,iterations=len(model.history)-1,status=model.status,initial_ll=model.history[0],final_ll=model.history[-1],retry=attempt))
    return models,diag


# ============================================================================
# C7 — Đếm tham số mô hình
# Dùng khi hòa Validation Accuracy.
# ============================================================================
def parameter_count(lab,s,m):
    return sum(max(3,s*count_phonemes(w))*(2*39*m+m-1)+max(3,s*count_phonemes(w))-1 for w in lab.values())


# ============================================================================
# D1 — Nhận dạng bằng Forward
# Argmax log-likelihood trong 52 HMM.
# ============================================================================
def evaluate(models,items,F,lab):
    codes=sorted(models)
    X=np.concatenate([F[p] for p,_,_ in items])
    lens=np.array([len(F[p]) for p,_,_ in items],dtype=np.int64)
    scores=np.stack([models[k].score_many(X,lens) for k in codes],axis=1)
    if not np.isfinite(scores).all():
        raise ValueError('Score NaN/Inf')
    rows=[]
    for (p,s,k),sc in zip(items,scores):
        i=int(np.argmax(sc))
        pred=codes[i]
        rows.append(dict(file=p.name,speaker=s,label_code=k,label=lab[k],pred_code=pred,pred=lab[pred],correct=int(k==pred),log_likelihood=float(sc[i])))
    return rows,scores


# ============================================================================
# D2 — Tính Accuracy
# Tỷ lệ dự đoán đúng.
# ============================================================================
def acc(rows):
    return float(100*np.mean([r['correct'] for r in rows]))


# ============================================================================
# D3a — Xuất bảng CSV
# Lưu dự đoán, khảo sát, chẩn đoán.
# ============================================================================
def write_csv(path,rows):
    if not rows:
        return
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


# ============================================================================
# D3b — Xuất JSON
# Lưu cấu hình và split.
# ============================================================================
def js(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


# ============================================================================
# D4 — Lưu 52 HMM
# NPZ và manifest; tương thích model cũ.
# ============================================================================
def save_models(out,models,mu,sd,manifest):
    data={'mu':mu,'sd':sd}
    for k,m in models.items():
        for name in ('means','covars','weights','pstay'):
            data[f'{k}_{name}']=getattr(m,name)
        data[f'{k}_ll']=np.array(m.history)
        for i,d in enumerate(m.snapshots):
            for name in ('means','covars','weights','pstay','iter'):
                data[f'{k}_snap{i}_{name}']=np.asarray(d[name])
    np.savez_compressed(out/'models.npz',**data)
    manifest['model_sha256']=hashlib.sha256((out/'models.npz').read_bytes()).hexdigest()
    js(out/'manifest.json',manifest)


# ============================================================================
# VẼ HÌNH — Hàm lưu PNG
# Dùng chung mọi biểu đồ.
# ============================================================================
def save(fig,path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.tight_layout()
    fig.savefig(path,dpi=135)
    plt.close(fig)


# ============================================================================
# VẼ HÌNH A1–A5, B1–B12
# Waveform, framing, Otsu, pre-emphasis, FFT, Mel, MFCC39.
# ============================================================================
def steps(x,c,folder,label):
    X,d=extract(x,c,True)
    folder=Path(folder)
    s,e=d['s'],d['e']
    z=d['seg']
    t=np.arange(len(x))/SR
    # VẼ HÌNH A1 — Waveform và vùng từ.
    fig,ax=plt.subplots(figsize=(10,3))
    ax.plot(t,x,lw=.65)
    ax.axvspan(s/SR,e/SR,alpha=.2,label='Kept word')
    ax.set(xlabel='Time (s)',ylabel='Amplitude',title=f'A01 — {label}: whole word')
    ax.legend()
    save(fig,folder/'A01_waveform_word.png')
    # VẼ HÌNH A2 — Frame/Hop.
    fig,ax=plt.subplots(figsize=(10,3))
    ax.plot(t,x,lw=.7)
    k=min(s,len(x)-1)
    ax.set_xlim(k/SR,min(len(x),k+1600)/SR)
    for i in range(4):
        ax.axvspan((k+160*i)/SR,(k+160*i+400)/SR,alpha=.10,label='25 ms / hop 10 ms' if i==0 else None)
    ax.legend()
    ax.set(xlabel='Time (s)',title='A02 — segmentation framing')
    save(fig,folder/'A02_framing.png')
    # VẼ HÌNH A3–A4 — Log-STE, ngưỡng Otsu, histogram.
    fig,ax=plt.subplots(2,1,figsize=(9,5))
    ax[0].plot((np.arange(len(z['E']))*160+200)/SR,z['E'])
    ax[0].axhline(z['thr'],ls='--',label=f'Otsu {z["thr"]:.2f} dB')
    ax[0].legend()
    ax[0].set(xlabel='Time (s)',ylabel='log STE (dB)')
    ax[1].hist(z['E'],bins=100)
    ax[1].axvline(z['thr'],ls='--')
    ax[1].set(xlabel='log STE (dB)',ylabel='Frames')
    save(fig,folder/'A03_energy_histogram.png')
    # VẼ HÌNH B1 — Pre-emphasis.
    fig,ax=plt.subplots(2,1,figsize=(9,5))
    ax[0].plot(d['y'])
    ax[0].set_title('Before pre-emphasis')
    ax[1].plot(d['yp'])
    ax[1].set_title(f'After pre-emphasis α={c.pre}')
    save(fig,folder/'B01_preemphasis.png')
    # VẼ HÌNH B2–B4 — Window và FFT.
    i=len(d['F'])//2
    fig,ax=plt.subplots(2,1,figsize=(9,5))
    ax[0].plot(d['F'][i],label='Raw frame')
    ax[0].plot(d['W'][i],label=c.window)
    ax[0].legend()
    ax[0].set(xlabel='Sample',title=f'{c.frame_ms} ms / hop {c.hop_ms} ms')
    ax[1].plot(np.fft.rfftfreq(c.n_fft,1/SR),d['P'][i])
    ax[1].set(xlabel='Hz',title=f'FFT {c.n_fft}, power={c.power}')
    save(fig,folder/'B02_window_fft.png')
    # VẼ HÌNH B5–B6 — Mel, Log-Mel.
    fig,ax=plt.subplots(3,1,figsize=(9,7))
    ax[0].plot(np.fft.rfftfreq(c.n_fft,1/SR),d['bank'].T)
    ax[0].set_title(f'{c.n_mels} Mel filters')
    ax[1].plot(d['mel'][:,i])
    ax[1].set_title('Mel bands')
    ax[2].plot(d['log'][:,i])
    ax[2].set_title('Log-Mel')
    save(fig,folder/'B03_mel_log.png')
    # VẼ HÌNH B8–B12 — MFCC, Delta, Acceleration.
    fig,ax=plt.subplots(3,1,figsize=(10,7))
    for j,a in enumerate(ax):
        im=a.imshow(X[:,13*j:13*(j+1)].T,aspect='auto',origin='lower',cmap='viridis')
        a.set(title=['Static 13','Delta 13','Acceleration 13'][j],ylabel='Coefficient',xlabel='Frame')
        fig.colorbar(im,ax=a)
    save(fig,folder/'B04_MFCC39.png')


# ============================================================================
# VẼ HÌNH B — So sánh các option
# Pre-emphasis, window, FFT, Mel trên cùng WAV/frame.
# ============================================================================
def option_plots(x,c,folder):
    """Cùng một WAV/frame thật để minh họa các option, không phải train riêng."""
    from dataclasses import replace
    from scipy.signal import get_window
    import librosa
    folder=Path(folder)
    X,d=extract(x,c,True)
    y=d['y']
    n=c.frame_ms*16
    sample=d['F'][len(d['F'])//2]
    yp=y.copy()
    yp[1:]=y[1:]-.97*y[:-1]
    fig,axs=plt.subplots(2,1,figsize=(10,5),sharex=True)
    axs[0].plot(np.arange(len(y))/SR,y)
    axs[0].set_title('α=0 — no pre-emphasis')
    axs[1].plot(np.arange(len(yp))/SR,yp)
    axs[1].set_title('α=0.97 — pre-emphasis')
    axs[1].set_xlabel('Time in word (s)')
    save(fig,folder/'B01b_preemphasis_options.png')
    fig,axs=plt.subplots(2,1,figsize=(10,6))
    for w in ('hamming','hann'):                  # Chapter 6 tr. 53: Hamm/Hann
        win=get_window(w,n,fftbins=True)
        axs[0].plot(win,label=w)
        axs[1].plot(sample*win,label=w,alpha=.8)
    axs[0].legend()
    axs[1].legend()
    axs[0].set_title('Window coefficients')
    axs[1].set(xlabel='Samples in same frame',title='Same frame after each window')
    save(fig,folder/'B02b_window_options.png')
    fig,axs=plt.subplots(3,1,figsize=(10,6),sharex=True)
    windowed=sample*get_window(c.window,n,fftbins=True)
    for ax,N in zip(axs,(512,1024,2048)):
        f=np.fft.rfftfreq(N,1/SR)
        p=np.abs(np.fft.rfft(windowed,n=N))**2
        db=10*np.log10(np.maximum(p,1e-12))
        ax.plot(f,db,marker='.',ms=2,lw=.7)
        ax.set(xlim=(0,2500),ylabel='dB',title=f'N_FFT={N} — spacing {SR/N:.4g} Hz')
    axs[-1].set_xlabel('Hz (zoom 0–2500)')
    save(fig,folder/'B02c_fft_options.png')
    fig,axs=plt.subplots(3,1,figsize=(10,6),sharex=True)
    f=np.fft.rfftfreq(c.n_fft,1/SR)
    for ax,nm in zip(axs,(26,40,64)):
        ax.plot(f,librosa.filters.mel(sr=SR,n_fft=c.n_fft,n_mels=nm).T,lw=.7)
        ax.set_title(f'{nm} Mel filters (Slaney)')
    axs[-1].set_xlabel('Frequency (Hz)')
    save(fig,folder/'B03b_mel_options.png')


# ============================================================================
# VẼ HÌNH C1 — Phân bố 52 từ
# Hai chiều c1/c2; mean chỉ dùng để vẽ.
# ============================================================================
def scatter(items,F,lab,folder):
    codes=sorted(lab)
    X=np.stack([F[p].mean(0) for p,_,_ in items])
    y=np.array([k for _,_,k in items])
    fig,ax=plt.subplots(figsize=(13,8))
    cmap=plt.get_cmap('turbo',52)
    for i,k in enumerate(codes):
        m=y==k
        ax.scatter(X[m,1],X[m,2],s=12,alpha=.7,color=cmap(i),label=lab[k])
    ax.set(xlabel='MFCC c1 (file mean)',ylabel='MFCC c2 (file mean)',title='52 words — original two feature dimensions (visualization only)')
    ax.legend(ncol=4,fontsize=7,bbox_to_anchor=(1.01,1),loc='upper left')
    save(fig,Path(folder)/'C01_scatter_52words.png')
    subset=['VC035','VC034','VC036','VC038','VC020','VC011']
    fig,ax=plt.subplots(figsize=(8,5))
    for k in subset:
        m=y==k
        ax.scatter(X[m,1],X[m,2],label=lab[k])
    ax.legend()
    ax.set(xlabel='MFCC c1',ylabel='MFCC c2',title='Selected words — file means')
    save(fig,Path(folder)/'C02_scatter_selected.png')
    fig,ax=plt.subplots(figsize=(10,6))
    for k in subset:
        pts=np.concatenate([F[p] for p,_,u in items if u==k])
        ax.scatter(pts[:,1],pts[:,2],s=9,alpha=.28,label=lab[k])
    ax.legend()
    ax.set(xlabel='MFCC c1 (frame)',ylabel='MFCC c2 (frame)',title='Selected words — actual MFCC frames, no averaging')
    save(fig,Path(folder)/'C02b_scatter_frames.png')


# ============================================================================
# VẼ HÌNH C5 — Hội tụ EM/GMM
# Log-likelihood, Gaussian và transition.
# ============================================================================
def em_plots(models,lab,folder,items=None,F=None):
    folder=Path(folder)
    codes=sorted(models)
    fig,axes=plt.subplots(13,4,figsize=(14,26))
    for ax,k in zip(axes.flat,codes):
        m=models[k]
        ax.plot(np.arange(len(m.history)),m.history)
        ax.set_title(f'{lab[k]} ({m.status})',fontsize=8)
        ax.tick_params(labelsize=6)
        ax.set_xlabel('EM',fontsize=7)
    save(fig,folder/'C03_EM_52words.png')
    for k in ('VC035','VC038','VC011'):
        m=models[k]
        snaps=m.snapshots
        if not snaps:
            continue
        state=len(m.means)//2
        fig,axs=plt.subplots(1,len(snaps),figsize=(3.4*len(snaps),3.5),sharex=True,sharey=True,squeeze=False)
        points=None
        if items is not None and F is not None:
            chunks=[]
            for p,_,u in items:
                if u==k:
                    _,seq=m.decode(F[p])
                    chunks.append(F[p][seq==state])
            if chunks:
                points=np.concatenate(chunks)
        for ax,d in zip(axs[0],snaps):
            if points is not None and len(points):
                ax.scatter(points[:,1],points[:,2],s=5,alpha=.16,color='gray',label='Final Viterbi frames')
            for j,(mu,v,w) in enumerate(zip(d['means'][state],d['covars'][state],d['weights'][state])):
                ax.add_patch(Ellipse((mu[1],mu[2]),4*np.sqrt(v[1]),4*np.sqrt(v[2]),fill=False,edgecolor=f'C{j}',lw=2))
                ax.scatter(mu[1],mu[2],color=f'C{j}',label=f'G{j+1} w={w:.2f}')
            ax.autoscale_view()
            ax.set(title=f'EM {d["iter"]}',xlabel='c1')
            ax.legend(fontsize=7)
        axs[0,0].set_ylabel('c2')
        fig.suptitle(f'{lab[k]} — state {state+1}, diagonal Gaussian, 2σ axes')
        save(fig,folder/f'C04_GMM_{k}.png')
        fig,ax=plt.subplots(figsize=(8,4))
        T=np.diag(m.pstay)+np.diag(1-m.pstay[:-1],1)
        im=ax.imshow(T,vmin=0,vmax=1)
        fig.colorbar(im,ax=ax)
        ax.set(title=f'{lab[k]} — learned transition matrix',xlabel='Next state',ylabel='Current state')
        save(fig,folder/f'C05_transition_{k}.png')


# ============================================================================
# VẼ HÌNH C5, D2 — Hội tụ và Validation
# Gaussian từng state, heatmap HMM và Accuracy từng speaker.
# ============================================================================
def additional_plots(models,lab,items,F,rows,grid,folder):
    folder=Path(folder)
    codes=['VC035','VC038','VC011']
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for ax,k in zip(axes,codes):
        m=models[k]
        ax.plot(np.arange(len(m.history)),m.history,marker='.',ms=2)
        ax.set(title=f'{lab[k]} — {m.status}',xlabel='EM iteration',ylabel='Log-likelihood')
    save(fig,folder/'C03b_EM_examples.png')
    k='VC035'
    m=models[k]
    snaps=[m.snapshots[0],m.snapshots[len(m.snapshots)//2],m.snapshots[-1]]
    S=len(m.means)
    fig,axes=plt.subplots(S,3,figsize=(12,2.7*S),squeeze=False,sharex='row',sharey='row')
    pts=[[] for _ in range(S)]
    for p,_,u in items:
        if u==k:
            _,states=m.decode(F[p])
            for j in range(S):
                pts[j].append(F[p][states==j])
    for j in range(S):
        P=np.concatenate(pts[j])
        for ax,d in zip(axes[j],snaps):
            if len(P):
                ax.scatter(P[:,1],P[:,2],s=5,alpha=.15,color='gray')
            for g,(mu,v,w) in enumerate(zip(d['means'][j],d['covars'][j],d['weights'][j])):
                ax.add_patch(Ellipse((mu[1],mu[2]),4*np.sqrt(v[1]),4*np.sqrt(v[2]),fill=False,edgecolor=f'C{g}',lw=1.5))
                ax.scatter(mu[1],mu[2],color=f'C{g}',s=12)
            ax.autoscale_view()
            ax.set_title(f'S{j+1} / EM {d["iter"]}',fontsize=10)
        axes[j,0].set_ylabel('c2')
    for ax in axes[-1]:
        ax.set_xlabel('c1')
    fig.suptitle('Không — all states, Gaussian centers and ±2σ; background: final Viterbi frames')
    save(fig,folder/'C04b_GMM_all_states_VC035.png')
    mat=np.full((3,3),np.nan)
    for r in grid:
        if r['status']=='ok':
            mat[int(r['states_per_phone'])-1,int(r['nMixes'])-1]=float(r['validation_acc'])
    fig,ax=plt.subplots(figsize=(5.5,4.6))
    im=ax.imshow(mat,vmin=0,vmax=100,cmap='Blues')
    fig.colorbar(im,ax=ax,label='CV 4-fold (%)')
    for i in range(3):
        for j in range(3):
            if np.isfinite(mat[i,j]):
                ax.text(j,i,f'{mat[i,j]:.2f}%',ha='center',va='center',color='white' if mat[i,j]>65 else 'black')
    ax.set_xticks(range(3),[1,2,3])
    ax.set_yticks(range(3),[1,2,3])
    ax.set(xlabel='Gaussian mixtures per state',ylabel='States / estimated phoneme',title='HMM model selection — 4-fold CV by speaker')
    save(fig,folder/'C06b_hmm_heatmap.png')
    speakers=sorted({r['speaker'] for r in rows})
    scores=[100*np.mean([int(r['correct']) for r in rows if r['speaker']==s]) for s in speakers]
    fig,ax=plt.subplots(figsize=(7,4))
    ax.bar(speakers,scores)
    ax.set(ylim=(0,108),ylabel='CV accuracy (%)',xlabel='Speaker (out-of-fold)')
    for i,v in enumerate(scores):
        ax.text(i,v+1,f'{v:.1f}%',ha='center')
    save(fig,folder/'C07_validation_by_speaker.png')


# ============================================================================
# VẼ HÌNH D2 — Confusion Matrix
# Xuất ma trận CSV và PNG.
# ============================================================================
def confusion(rows,lab,folder,tag):
    import csv
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    codes=sorted(lab)
    ids={k:i for i,k in enumerate(codes)}
    cm=np.zeros((52,52),int)
    for r in rows:
        cm[ids[r['label_code']],ids[r['pred_code']]]+=1
    with (folder/f'confusion_{tag}.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['true/pred']+[lab[k] for k in codes])
        w.writerows([[lab[k],*cm[i]] for i,k in enumerate(codes)])
    fig,ax=plt.subplots(figsize=(14,13))
    im=ax.imshow(cm,cmap='Blues')
    fig.colorbar(im,ax=ax,shrink=.8)
    ax.set_xticks(range(52),[lab[k] for k in codes],rotation=90,fontsize=7)
    ax.set_yticks(range(52),[lab[k] for k in codes],fontsize=7)
    ax.set(xlabel='Predicted',ylabel='True',title=f'{tag} — accuracy {np.trace(cm)/max(cm.sum(),1)*100:.2f}%')
    for i,j in zip(*np.nonzero(cm)):
        ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=5,color='white' if cm[i,j]>.5*cm.max() else 'black')
    save(fig,folder/f'confusion_{tag}.png')
    return cm


# ============================================================================
# D5 — CHƯƠNG TRÌNH TRAIN CHÍNH
# Validation 15/5 speaker → khảo sát feature → HMM grid → re-train → lưu → vẽ.
# ============================================================================
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=Path,default=DATA/'train')
    p.add_argument('--labels',type=Path,default=DATA/'TextLabels.txt')
    p.add_argument('--out',type=Path)
    p.add_argument('--survey',action='store_true',help='Khảo sát thêm các cấu hình đặc trưng bằng CV (mặc định: chỉ dùng BASE theo TLTK)')
    p.add_argument('--grid-only',action='store_true',help='(giữ để tương thích) mặc định đã chỉ chạy lưới HMM')
    p.add_argument('--smoke',action='store_true',help='Chạy kiểm tra 1 cấu hình, 3 EM, không dùng làm kết quả chính thức')
    a=p.parse_args()
    out=a.out or (ROOT/'results_smoke' if a.smoke else OUT)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():
        raise FileExistsError(f'{out} đã có model; dùng --out tên mới để không trộn kết quả')
    # A1 — Đọc nhãn, WAV và chuẩn hóa.
    lab=load_labels(a.labels)
    items=list_files(a.train,lab,True)
    waves={p:load_wav(p) for p,_,_ in items}
    # D5a — BƯỚC 2d: 4-fold CV THEO NGƯỜI NÓI (5 người/fold). Mỗi người đúng 1 lần nằm ở fold kiểm tra,
    # nên điểm CV không bị thổi phồng do chọn đi chọn lại trên cùng một nhóm người.
    speakers=sorted({s for _,s,_ in items})
    perm=[str(x) for x in np.random.default_rng(SEED).permutation(speakers)]
    folds=[sorted(perm[i::4]) for i in range(4)]
    js(out/'split.json',dict(cv='4-fold theo người nói',folds=folds,seed=SEED))
    write_csv(out/'vocab_nstates.csv',[dict(code=k,word=v,phonemes=count_phonemes(v),**{f's{s}':max(3,s*count_phonemes(v)) for s in (1,2,3)}) for k,v in lab.items()])
    max_iter=3 if a.smoke else 60
    print(f'4-fold CV theo người nói: {folds}; Test không đọc',flush=True)

    def cv_eval(raw,c,s,m,stage,name):
        """Train trên 15 người, đánh giá 5 người còn lại, lặp 4 fold. Trả về acc từng fold + dự đoán out-of-fold."""
        accs,oof,dg_all=[],[],[]
        for k,f in enumerate(folds,1):
            tr=[i for i in items if i[1] not in f]
            va=[i for i in items if i[1] in f]
            F,_,_=normalize(raw,tr,c)                 # chuẩn hoá (nếu có) chỉ fit trên fold train
            models,dg=train_all(tr,F,lab,s,m,max_iter)
            rows,_=evaluate(models,va,F,lab)
            for r in rows:
                r['fold']=k
            accs.append(acc(rows))
            oof.extend(rows)
            dg_all.extend(dict(stage=stage,config=name,fold=k,**r) for r in dg)
        return accs,oof,dg_all

    # D5b — (tuỳ chọn --survey) khảo sát đặc trưng bằng CV với HMM tham chiếu s=2, m=1.
    candidates=list(experiments()) if a.survey and not a.smoke else [('BASE',BASE)]
    survey=[]
    best=None
    all_diag=[]
    for name,c in candidates:
        t=time.time()
        if len(candidates)==1:                       # không khảo sát: dùng thẳng BASE theo TLTK
            best=(0.,name,c)
            break
        try:
            raw,_=config_features(items,waves,c)
            accs,_,dg=cv_eval(raw,c,2,1,'feature',name)
            v=float(np.mean(accs))
            survey.append(dict(config=name,status='ok',cv_acc=round(v,2),cv_std=round(float(np.std(accs)),2),
                               **{f'fold{k}':round(x,2) for k,x in enumerate(accs,1)},seconds=round(time.time()-t,2),**asdict(c)))
            all_diag.extend(dg)
            if best is None or v>best[0]:
                best=(v,name,c)
            print(f'FEATURE {name}: CV={v:.2f}% {[round(x,1) for x in accs]}',flush=True)
        except ValueError as e:
            survey.append(dict(config=name,status='failed',error=str(e),**asdict(c)))
            print(f'FEATURE FAILED {name}: {e}',flush=True)
        write_csv(out/'feature_survey.csv',survey)
        write_csv(out/'training_diagnostics.csv',all_diag)
    if best is None:
        raise RuntimeError('Không có cấu hình feature hợp lệ')
    _,name,c=best
    raw,meta=config_features(items,waves,c)
    write_csv(out/'segmentation_frames.csv',meta)

    # D5c — BƯỚC 2c/d: lưới bắt buộc nStates (s trạng thái/âm vị) × nMixes, chọn bằng 4-fold CV.
    grid=[]
    winner=None
    for s,m in ([(2,1)] if a.smoke else [(s,m) for s in (1,2,3) for m in (1,2,3)]):
        try:
            accs,oof,dg=cv_eval(raw,c,s,m,'grid',f's{s}_m{m}')
            v=float(np.mean(accs))
            grid.append(dict(N_MFCC=39,states_per_phone=s,nMixes=m,status='ok',validation_acc=round(v,2),
                             cv_std=round(float(np.std(accs)),2),**{f'fold{k}':round(x,2) for k,x in enumerate(accs,1)},
                             parameter_count=parameter_count(lab,s,m)))
            all_diag.extend(dg)
            if winner is None or (v,-parameter_count(lab,s,m),-s,-m)>(winner[0],-parameter_count(lab,winner[1],winner[2]),-winner[1],-winner[2]):
                winner=(v,s,m,oof,accs)
            print(f'GRID s={s},m={m}: CV={v:.2f}% {[round(x,1) for x in accs]}',flush=True)
        except ValueError as e:
            grid.append(dict(N_MFCC=39,states_per_phone=s,nMixes=m,status='failed',error=str(e)))
            print(f'GRID FAILED: {e}',flush=True)
        write_csv(out/'hmm_grid.csv',grid)
        write_csv(out/'training_diagnostics.csv',all_diag)
    if winner is None:
        raise RuntimeError('Không có HMM hợp lệ')
    v,s,m,rows,fold_accs=winner
    write_csv(out/'predictions_cv.csv',rows)
    cm=confusion(rows,lab,out/'figures','cv')
    # D5d — BƯỚC 2e: re-train trên toàn bộ 1040 WAV, fit lại normalization.
    F,mu,sd=normalize(raw,items,c)
    models,dg=train_all(items,F,lab,s,m,max_iter,trace=True)
    all_diag.extend(dict(stage='retrain',config=f's{s}_m{m}',**r) for r in dg)
    write_csv(out/'training_diagnostics.csv',all_diag)
    trainrows,_=evaluate(models,items,F,lab)
    write_csv(out/'predictions_train.csv',trainrows)
    manifest=dict(config=asdict(c),config_name=name,states_per_phone=s,nMixes=m,N_MFCC=39,labels=lab,validation_acc=v,cv_acc=v,cv_fold_acc=fold_accs,cv_folds=folds,train_acc=acc(trainrows),train_speakers=sorted({i[1] for i in items}),smoke=a.smoke,seed=SEED,iterations=max_iter,code_version=1)
    manifest['train_audio_sha256']=sorted({hashlib.sha256(p.read_bytes()).hexdigest() for p,_,_ in items})
    manifest['code_version']=2
    save_models(out,models,mu,sd,manifest)
    print('Saved 52 models; selected',name,'s=',s,'mixes=',m,'CV=',round(v,2),'Train=',round(acc(trainrows),2),flush=True)
    # VẼ HÌNH A/B/C/D — Hình từ dữ liệu thật sau khi đã lưu model/kết quả.
    folder=out/'figures'/'presentation'
    sample=next(p for p,sp,k in items if sp=='A' and k=='VC035')
    steps(waves[sample],c,folder,'A35 — Không')
    scatter(items,raw,lab,folder)
    em_plots(models,lab,folder,items,F)
    option_plots(waves[sample],c,folder)
    additional_plots(models,lab,items,F,rows,grid,folder)
    for group,rs in [('feature',survey),('hmm',grid)]:
        good=[r for r in rs if r['status']=='ok']
        fig,ax=plt.subplots(figsize=(10,5))
        if not good:
            plt.close(fig)
            continue
        names=[r['config'] if group=='feature' else f"s{r['states_per_phone']}/m{r['nMixes']}" for r in good]
        ax.bar(names,[r['cv_acc'] if group=='feature' else r['validation_acc'] for r in good])
        ax.tick_params(axis='x',rotation=65)
        ax.set(ylabel='CV 4-fold accuracy (%)',ylim=(0,100))
        save(fig,folder/f'C06_{group}_comparison.png')
    (out/'summary.txt').write_text(f'CV 4-fold theo người nói = {v:.2f}% (folds {[round(x,2) for x in fold_accs]})\nTrain (sau re-train) = {acc(trainrows):.2f}%\nConfig={name}, s={s}, m={m}\nSmoke={a.smoke}\nTest chính thức: chạy chaytest.py tại buổi thi\n',encoding='utf8')


if __name__ == "__main__":
    main()
