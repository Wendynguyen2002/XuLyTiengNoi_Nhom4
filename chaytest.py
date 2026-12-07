"""BT4 — BƯỚC 3: Test 52 từ, không huấn luyện lại.
A/B dùng hàm từ xulytrain; C nạp HMM; D nhận dạng, đánh giá và Viterbi.
"""
from xulytrain import (Config, list_files, load_wav, extract, count_phonemes,
                       Model, evaluate, write_csv, acc, ROOT, OUT,
                       confusion, save, SR, plt)
import argparse, json, hashlib
from pathlib import Path
import numpy as np


# ============================================================================
# VẼ HÌNH D3 — Viterbi 5 mẫu Test
# Waveform, MFCC39, chuỗi state, top 5 log-likelihood.
# ============================================================================
def viterbi_plot(x,X,d,c,model,sc,codes,lab,true,pred,path):
    val,states=model.decode(X)
    h=c.hop_ms/1000
    centers=(np.arange(len(X))*c.hop_ms+c.frame_ms/2)/1000
    fig,ax=plt.subplots(4,1,figsize=(11,8))
    ax[0].plot(np.arange(d['e']-d['s'])/SR,x[d['s']:d['e']],lw=.6)
    ax[0].set_title(f'True: {lab[true]} | Pred: {lab[pred]} | Viterbi {val:.1f}')
    ax[0].set_xlabel('Time in word (s)')
    ax[1].imshow(X.T,aspect='auto',origin='lower',extent=[centers[0]-h/2,centers[-1]+h/2,-.5,38.5])
    ax[1].set(ylabel='MFCC39',xlabel='Time in word (s)')
    ax[2].step(centers,states+1,where='mid')
    ax[2].set(xlabel='Time in word (s)',ylabel='State',yticks=range(1,len(model.means)+1))
    ix=np.argsort(sc)[-5:]
    ax[3].barh([lab[codes[i]] for i in ix],sc[ix])
    ax[3].set_xlabel('Forward log-likelihood (top 5)')
    save(fig,path)
    return val,states,centers


# ============================================================================
# D — CHƯƠNG TRÌNH TEST CHÍNH
# Không gọi fit. Dùng đúng tham số và model Train.
# ============================================================================
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--test',type=Path,default=ROOT/'Dataset_words'/'test')
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--allow-reused-speaker-ids',action='store_true',help='Chỉ dùng khi thầy xác nhận mã speaker Test trùng nhưng người nói khác')
    p.add_argument('--demo',action='store_true',help='Chạy kiểm tra trên dữ liệu có sẵn; không phải Test chính thức')
    a=p.parse_args()
    # A1 / C1 — Đọc danh sách Test, manifest và cấu hình đã chọn.
    manifest=json.loads((a.out/'manifest.json').read_text(encoding='utf8'))
    lab=manifest['labels']
    c=Config(**manifest['config'])
    items=list_files(a.test,lab)
    overlap={s for _,s,_ in items}&set(manifest['train_speakers'])
    if not a.demo and manifest['smoke']:
        raise ValueError('Model smoke không được dùng làm Test chính thức')
    if not a.demo and overlap and not a.allow_reused_speaker_ids:
        raise ValueError(f'Mã speaker Test trùng Train {overlap}; xác minh với GV, nếu mã được dùng lại cho người khác thì --allow-reused-speaker-ids')
    if not a.demo and 'train_audio_sha256' in manifest:
        known=set(manifest['train_audio_sha256'])
        duplicates=[str(p) for p,_,_ in items if hashlib.sha256(p.read_bytes()).hexdigest() in known]
        if duplicates:
            raise ValueError(f'Test chứa WAV giống hệt Train: {duplicates[:5]}')
    if len(items)<5:
        raise ValueError('Cần ít nhất 5 WAV để xuất Viterbi theo đề')
    # C2 — Nạp và kiểm tra 52 HMM đã lưu.
    file=a.out/'models.npz'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==manifest['model_sha256'],'Model không khớp manifest'
    with np.load(file,allow_pickle=False) as z:
        models={k:Model(*(z[f'{k}_{n}'] for n in ('means','covars','weights','pstay'))) for k in lab}
        mu=z['mu']
        sd=z['sd']
    if mu.shape!=(39,) or sd.shape!=(39,) or not np.isfinite(mu).all() or not np.isfinite(sd).all() or (sd<=0).any():
        raise ValueError('Normalization sai')
    for k,m in models.items():
        if m.means.shape!=(max(3,manifest['states_per_phone']*count_phonemes(lab[k])),manifest['nMixes'],39):
            raise ValueError(f'Model sai cấu hình: {k}')
    # A2–A5 / B1–B13 — BƯỚC 3a: xử lý Test cùng cấu hình Train.
    F={}
    meta=[]
    for path,s,k in items:
        X,d=extract(load_wav(path),c)
        F[path]=(X-mu)/sd
        meta.append(dict(file=path.name,**d))
    # D1–D2 — BƯỚC 3b: Forward trên 52 HMM, argmax log-likelihood.
    rows,scores=evaluate(models,items,F,lab)
    tag='demo' if a.demo else 'test'
    folder=a.out/tag
    folder.mkdir(exist_ok=True)
    write_csv(folder/'predictions.csv',rows)
    write_csv(folder/'segmentation.csv',meta)
    confusion(rows,lab,folder,tag)
    # D3 — BƯỚC 3c / VẼ HÌNH VITERBI: Viterbi của mô hình dự đoán, đúng 5 mẫu ngẫu nhiên.
    rng=np.random.default_rng(2026)
    picks=rng.choice(len(items),5,replace=False)
    codes=sorted(lab)
    vit=[]
    for j,i in enumerate(picks,1):
        path,s,k=items[i]
        pred=rows[i]['pred_code']
        x=load_wav(path)
        _,d=extract(x,c)
        val,states,centers=viterbi_plot(x,F[path],d,c,models[pred],scores[i],codes,lab,k,pred,folder/f'viterbi_{j}_{path.stem}.png')
        vit.extend(dict(file=path.name,true=lab[k],pred=lab[pred],frame=t,time_s=float(tm),state=int(q)+1,viterbi_score=float(val)) for t,(tm,q) in enumerate(zip(centers,states)))
    write_csv(folder/'viterbi_paths.csv',vit)
    # D4 — Xuất Accuracy theo speaker/lớp và tổng kết.
    for field in ('speaker','label_code'):
        write_csv(folder/f'accuracy_by_{field}.csv',[{field:k,'n':len(rr),'accuracy':acc(rr)} for k in sorted({r[field] for r in rows}) for rr in [[r for r in rows if r[field]==k]]])
    (folder/'summary.txt').write_text(f'{tag}: {acc(rows):.2f}% ({sum(r["correct"] for r in rows)}/{len(rows)})\n',encoding='utf8')
    print((folder/'summary.txt').read_text())


if __name__ == "__main__":
    main()
