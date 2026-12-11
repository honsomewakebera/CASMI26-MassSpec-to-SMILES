# CASMI26 セル2：官能基・部分構造予測（比較実験、結果のみ保存）
# 固定セル1（2003特徴量版）の直後に貼り付ける。BPE・Transformerは使用しない。
import os, sys, time, json, gc, random, importlib.util, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

# ============================================================
# 1. 設定
# ============================================================
SEED = 42
OUT = Path('/kaggle/working/casmi_functional_group_cv')
MODELS = ('mlp_bce', 'mlp_weighted_bce', 'mlp_ce', 'mlp_huber', 'mlp_joint_ce')
BACKEND = 'auto'                  # GPU優先、利用できなければCPU
EPOCH_CHECKPOINTS = (5, 10)        # ★変更箇所｜短時間の比較。必要なら (5, 10, 20) に変更
TRAIN_LIMIT = None                # None: 外側第1 Foldの全件
VAL_LIMIT = None                  # None: 外側第1 Foldの全件
AP_SAMPLES = 50000                # PR-AUC(AP)のみ共通固定サンプル。その他は全検証行
BATCH = 1024
PRED_BATCH = 4096
BUILD_BATCH = 16384
HIDDEN = (512, 256)
LR = 1e-3
WEIGHT_DECAY = 1e-4
POS_WEIGHT_MAX = 30.0             # 極端に希少な官能基の勾配を抑える上限
ATOM_LAMBDA = 1.0                 # 同時学習：L_group + lambda * L_atom
CPU_THREADS = min(4, os.cpu_count() or 1)

def save_csv(path, records):
    tmp = path.with_suffix(path.suffix + '.tmp')
    pd.DataFrame(records).to_csv(tmp, index=False)
    os.replace(tmp, path)


def save_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def seed_all():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)


def batches(n, size):
    for start in range(0, n, size): yield slice(start, min(start+size, n))


def get_base_stats(X, rows):
    a = np.asarray(X[np.ix_(rows, [0, 2])], dtype=np.float64)
    means = np.array([v[np.isfinite(v)].mean() if np.isfinite(v).any() else 0 for v in a.T], dtype=np.float32)
    stds = np.array([max(v[np.isfinite(v)].std(), 1e-6) if np.isfinite(v).any() else 1 for v in a.T], dtype=np.float32)
    return means, stds


def make_csr(X, rows, means, stds, n_adduct):
    # 共通入力：絶対500＋相対500、標準化質量2、欠損flag2、Adduct one-hot。
    # 疎行列をCPUモデルとMLPで共用。学習行・検証行のみ別々に作成。
    blocks = []
    for sl in batches(len(rows), BUILD_BATCH):
        rr = rows[sl]
        raw = np.concatenate([X[rr, :503], X[rr, 1003:1503]], axis=1).astype(np.float32, copy=False)
        m = raw[:, [0, 2]]; ok = np.isfinite(m)
        z = np.nan_to_num((m-means)/stds, nan=0, posinf=0, neginf=0)
        ad = raw[:, 1]; good = np.isfinite(ad) & (ad >= 0) & (ad < n_adduct)
        ad = np.where(good, ad, n_adduct).astype(np.int32)
        one = sparse.csr_matrix((np.ones(len(rr), np.float32), (np.arange(len(rr)), ad)), shape=(len(rr), n_adduct+1))
        peaks = np.nan_to_num(raw[:, 3:], nan=0, posinf=0, neginf=0)
        blocks.append(sparse.hstack([sparse.csr_matrix(np.column_stack([z, ~ok]).astype(np.float32)), one, sparse.csr_matrix(peaks)], format='csr', dtype=np.float32))
    result = sparse.vstack(blocks, format='csr', dtype=np.float32)
    result.sort_indices(); del blocks
    print('CSR', result.shape, 'nnz', result.nnz, 'MiB', (result.data.nbytes+result.indices.nbytes+result.indptr.nbytes)/2**20, flush=True)
    return result



# ============================================================
# 2. 教師データ：RDKit標準の部分構造カウント
# ============================================================
def extract_labels(unique):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Fragments
    RDLogger.DisableLog('rdApp.error'); RDLogger.DisableLog('rdApp.warning')
    defs = sorted((n, f) for n, f in vars(Fragments).items() if n.startswith('fr_') and callable(f))
    if not defs: raise RuntimeError('RDKit FragmentDescriptorsが見つからない')
    names = [n for n, _ in defs]
    descriptions = [f.__doc__ or '' for _, f in defs]
    groups = np.zeros((len(unique), len(defs)), np.int32)
    atoms = np.zeros((len(unique), 118), np.int32)
    valid = np.ones(len(unique), bool)
    for j, s in enumerate(unique):
        try:
            mol = Chem.MolFromSmiles(str(s))
            if mol is None or not mol.GetNumAtoms(): raise ValueError('invalid SMILES')
            # ★注目箇所｜標準SMARTSの部分構造マッチ数。官能基は互いに重複し得る。
            groups[j] = [f(mol) for _, f in defs]
            for a in mol.GetAtoms():
                z = a.GetAtomicNum()
                if not 1 <= z <= 118: raise ValueError('unsupported atom')
                atoms[j,z-1] += 1
                if z != 1: atoms[j,0] += a.GetTotalNumHs(includeNeighbors=False)
        except Exception:
            valid[j] = False; groups[j] = 0; atoms[j] = 0
        if (j+1) % 10000 == 0: print('GROUP LABELS', j+1, '/', len(unique), flush=True)
    return groups, atoms, valid, names, descriptions


# ============================================================
# 3. モデル：同じ中間層で損失と出力だけ変更
# ============================================================
class CountHead(nn.Module):
    def __init__(self, caps):
        super().__init__()
        # ★注目箇所｜同じクラス数の元素/官能基を束ね、一括CEで高速化。
        caps = np.asarray(caps, dtype=int)
        order = np.argsort(caps, kind='stable'); self.inverse = np.argsort(order).tolist()
        self.order = order.tolist(); self.blocks = []
        offset = 0; pos = 0
        for cap in np.unique(caps):
            k = int((caps == cap).sum()); width = int(cap)+1
            self.blocks.append((offset, offset+k*width, pos, pos+k, width))
            offset += k*width; pos += k
        self.linear = nn.Linear(HIDDEN[-1], offset)

    def forward(self, h): return self.linear(h)

    def loss(self, z, y):
        y = y[:, self.order].long(); total = z.new_zeros(())
        for a,b,c,d,w in self.blocks:
            total += F.cross_entropy(z[:,a:b].reshape(-1,w), y[:,c:d].reshape(-1), reduction='sum')
        return total/y.numel()

    def decode(self, z):
        expected=[]; modes=[]; presence=[]
        for a,b,c,d,w in self.blocks:
            p = z[:,a:b].reshape(len(z),d-c,w).float().softmax(dim=-1)
            expected.append((p*torch.arange(w,device=z.device)).sum(-1))
            modes.append(p.argmax(-1))
            presence.append(1-p[:,:,0])
        return tuple(torch.cat(v,1)[:,self.inverse] for v in (expected,modes,presence))


class GroupMLP(nn.Module):
    def __init__(self, d, gcaps, acaps, name):
        super().__init__(); self.name = name
        self.body = nn.Sequential(nn.Linear(d,HIDDEN[0]),nn.GELU(),nn.LayerNorm(HIDDEN[0]),
                                  nn.Linear(HIDDEN[0],HIDDEN[1]),nn.GELU(),nn.LayerNorm(HIDDEN[1]))
        self.is_ce = name in ('mlp_ce','mlp_joint_ce')
        self.is_binary = name in ('mlp_bce','mlp_weighted_bce')
        self.group = CountHead(gcaps) if self.is_ce else nn.Linear(HIDDEN[-1],len(gcaps))
        self.atom = CountHead(acaps) if name == 'mlp_joint_ce' else None

    def forward(self, x):
        h = self.body(x); g = self.group(h)
        return g, self.atom(h) if self.atom is not None else None


# ============================================================
# 4. 全件の評価（PR-AUCのみ固定サンプル）
# ============================================================
def safe_div(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=np.float64),where=np.asarray(b)!=0)


@torch.no_grad()
def evaluate(model, data, label_ids, labels, atoms, active, elem, caps, scales, sample, device, name, epoch):
    model.eval(); n=len(label_ids); g=labels.shape[1]
    tp=np.zeros(g,np.int64); fp=tp.copy(); fn=tp.copy(); positives=tp.copy()
    abs_sum=np.zeros(g); pos_abs=np.zeros(g); mode_abs=np.zeros(g)
    correct=np.zeros(g,np.int64); rounded_correct=correct.copy(); exact=0; exact_count=0; exact_round=0
    sample_scores=np.zeros((len(sample),g),np.float32)
    atom_abs=0.; atom_pos_abs=0.; atom_pos_n=0; atom_exact=0
    st=torch.as_tensor(scales,device=device); cap=torch.as_tensor(caps,device=device)
    for sl in batches(n,PRED_BATCH):
        ids=label_ids[sl]; y=labels[ids]; present=y>0
        z,az=model(torch.as_tensor(data[sl].toarray(),device=device))
        expected=mode=None
        if model.is_binary:
            active_score=z.sigmoid(); active_pred=active_score>=.5
        elif model.is_ce:
            expected,mode,active_score=model.group.decode(z); active_pred=active_score>=.5
        else:
            expected=(F.softplus(z)*st).minimum(cap); mode=expected.round()
            # Huberの連続個数は順位スコアとして使用（確率とは解釈しない）
            active_score=expected; active_pred=expected>=.5
        score=np.zeros(y.shape,np.float32); score[:,active]=active_score.cpu().numpy()
        pred=np.zeros(y.shape,bool); pred[:,active]=active_pred.cpu().numpy()
        tp+=(pred&present).sum(0); fp+=(pred&~present).sum(0); fn+=(~pred&present).sum(0)
        positives+=present.sum(0); exact+=int((pred==present).all(1).sum())
        a,b=np.searchsorted(sample,[sl.start,sl.stop]); sample_scores[a:b]=score[sample[a:b]-sl.start]
        if expected is not None:
            ep=np.zeros(y.shape,np.float32); ep[:,active]=expected.cpu().numpy()
            mp=np.zeros(y.shape,np.int32); mp[:,active]=mode.cpu().numpy().astype(np.int32)
            er=np.abs(ep-y); abs_sum+=er.sum(0,dtype=np.float64); pos_abs+=(er*present).sum(0,dtype=np.float64)
            mode_abs+=np.abs(mp-y).sum(0,dtype=np.float64)
            correct+=(mp==y).sum(0); exact_count+=int((mp==y).all(1).sum())
            rp=np.rint(ep).astype(np.int32); rounded_correct+=(rp==y).sum(0); exact_round+=int((rp==y).all(1).sum())
        if az is not None:
            ae,am,_=model.atom.decode(az); ay=atoms[ids]; p=np.zeros(ay.shape,np.float32); p[:,elem]=ae.cpu().numpy()
            m=np.zeros(ay.shape,np.int32); m[:,elem]=am.cpu().numpy(); err=np.abs(p-ay)
            atom_abs+=err[:,elem].sum(dtype=np.float64); atom_pos_abs+=(err*(ay>0)).sum(dtype=np.float64)
            atom_pos_n+=int((ay>0).sum()); atom_exact+=int((m==ay).all(1).sum())
    precision=safe_div(tp,tp+fp); recall=safe_div(tp,tp+fn); f1=safe_div(2*tp,2*tp+fp+fn)
    eval_groups=positives>0; active_mask=np.zeros(g,bool); active_mask[active]=True
    ap=np.full(g,np.nan); ys=labels[label_ids[sample]]>0
    for j in range(g):
        if 0 < ys[:,j].sum() < len(sample): ap[j]=average_precision_score(ys[:,j],sample_scores[:,j])
    def mean_or_nan(v, mask): return float(np.mean(v[mask])) if np.any(mask) else float('nan')
    apmask=np.isfinite(ap)
    row=dict(model=name,epoch=epoch,n=n,n_groups=g,train_active_groups=len(active),
        macro_precision=mean_or_nan(precision,eval_groups),macro_recall=mean_or_nan(recall,eval_groups),
        macro_f1=mean_or_nan(f1,eval_groups),micro_f1=float(safe_div(2*tp.sum(),2*tp.sum()+fp.sum()+fn.sum())),
        macro_f1_active=mean_or_nan(f1,eval_groups&active_mask),presence_exact=exact/n,
        macro_ap=mean_or_nan(ap,apmask),macro_ap_active=mean_or_nan(ap,apmask&active_mask),ap_n=len(sample),ap_groups=int(apmask.sum()))
    if not model.is_binary:
        row.update(count_mae=float(abs_sum.sum()/(n*g)),count_mae_present=float(safe_div(pos_abs.sum(),positives.sum())),
                   count_integer_mae=float(mode_abs.sum()/(n*g)),count_exact=float(exact_count/n),count_rounded_exact=float(exact_round/n))
    if model.atom is not None:
        row.update(atom_mae=atom_abs/(n*len(elem)),atom_mae_present=float(safe_div(atom_pos_abs,atom_pos_n)),atom_formula_exact=atom_exact/n)
    detail=[]
    for j in range(g):
        rec=dict(model=name,epoch=epoch,group_index=j,train_active=bool(active_mask[j]),n=n,positive=int(positives[j]),
                 tp=int(tp[j]),fp=int(fp[j]),fn=int(fn[j]),precision=precision[j],recall=recall[j],f1=f1[j],
                 average_precision=ap[j],ap_positive=int(ys[:,j].sum()))
        if not model.is_binary:
            rec.update(count_mae=abs_sum[j]/n,count_mae_present=pos_abs[j]/positives[j] if positives[j] else np.nan,
                       count_integer_mae=mode_abs[j]/n,count_accuracy=correct[j]/n,count_rounded_accuracy=rounded_correct[j]/n)
        detail.append(rec)
    return row,detail


# ============================================================
# 5. 学習と結果保存
# ============================================================
def run_model(name,tr,va,tr_ids,va_ids,labels,atoms,active,elem,gcaps,acaps,scales,pos_weight,sample,device,curves,summary,detail,group_names):
    seed_all(); model=GroupMLP(tr.shape[1],gcaps,acaps,name).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    st=torch.as_tensor(scales,device=device); pw=torch.as_tensor(pos_weight,device=device)
    for epoch in range(1,max(EPOCH_CHECKPOINTS)+1):
        t0=time.monotonic(); model.train(); order=np.random.default_rng(SEED+epoch).permutation(len(tr_ids))
        total=torch.zeros(3,device=device)
        for sl in batches(len(order),BATCH):
            ix=order[sl]; ids=tr_ids[ix]; x=torch.as_tensor(tr[ix].toarray(),device=device)
            y=torch.as_tensor(labels[ids][:,active],device=device)
            opt.zero_grad(set_to_none=True); z,az=model(x)
            atom_loss=z.new_zeros(())
            if model.is_binary:
                group_loss=F.binary_cross_entropy_with_logits(z,(y>0).float(),pos_weight=pw if name=='mlp_weighted_bce' else None)
            elif model.is_ce:
                group_loss=model.group.loss(z,y)
            else:
                group_loss=F.smooth_l1_loss(F.softplus(z),y.float()/st)
            if az is not None:
                ay=torch.as_tensor(atoms[ids][:,elem],device=device); atom_loss=model.atom.loss(az,ay)
            loss=group_loss+ATOM_LAMBDA*atom_loss; loss.backward(); opt.step()
            total+=torch.stack((loss.detach(),group_loss.detach(),atom_loss.detach()))*len(ix)
        loss,gl,al=(total/len(tr_ids)).cpu().tolist()
        rec=dict(model=name,epoch=epoch,train_loss=loss,group_loss=gl,atom_loss=al,seconds=time.monotonic()-t0)
        curves.append(rec); save_csv(OUT/'learning_curve.csv',curves); print('TRAIN',rec,flush=True)
        if epoch in EPOCH_CHECKPOINTS:
            t1=time.monotonic()
            row,rows=evaluate(model,va,va_ids,labels,atoms,active,elem,gcaps,scales,sample,device,name,epoch)
            row['eval_seconds']=time.monotonic()-t1; summary.append(row)
            for r in rows: r['group']=group_names[r['group_index']]
            detail.extend(rows); save_csv(OUT/'summary.csv',summary); save_csv(OUT/'per_group.csv',detail)
            print('EVAL',row,flush=True)
    del model,opt; gc.collect()
    if device.type=='cuda': torch.cuda.empty_cache()


def main():
    start=time.monotonic(); OUT.mkdir(parents=True,exist_ok=True); seed_all(); torch.set_num_threads(CPU_THREADS)
    if importlib.util.find_spec('rdkit') is None: subprocess.check_call([sys.executable,'-m','pip','install','-q','rdkit'])
    from rdkit import Chem, rdBase
    assert all(k in globals() for k in ('x_train','y_train','adduct_categories')), '先に固定セル1を実行'
    X=x_train; assert X.shape[1]==2003 and len(X)==len(y_train)
    codes,unique=pd.factorize(y_train.astype(str),sort=False); codes=np.asarray(codes,np.int32); unique=np.asarray(unique,dtype=str)
    train,val=next(GroupKFold(n_splits=3).split(np.arange(len(X)),groups=codes))
    assert not np.intersect1d(codes[train],codes[val]).size
    labels,atoms,valid,names,descs=extract_labels(unique)
    nt,nv=len(train),len(val); train=train[valid[codes[train]]]; val=val[valid[codes[val]]]
    invalid_train,invalid_val=nt-len(train),nv-len(val)
    if TRAIN_LIMIT is not None: train=np.sort(np.random.default_rng(SEED+97).choice(train,min(TRAIN_LIMIT,len(train)),replace=False))
    if VAL_LIMIT is not None: val=np.sort(np.random.default_rng(SEED+96).choice(val,min(VAL_LIMIT,len(val)),replace=False))
    tr_ids=codes[train]; va_ids=codes[val]; tr_labels=np.unique(tr_ids)
    # 学習側だけで出力クラス上限・重みを決定。未知官能基はゼロ予測として評価に残す。
    gmax=labels[tr_labels].max(0); active=np.flatnonzero(gmax>0); gcaps=gmax[active]
    amax=atoms[tr_labels].max(0); elem=np.flatnonzero(amax>0); acaps=amax[elem]
    if not len(active) or not len(elem): raise RuntimeError('教師データが空')
    freq=np.bincount(tr_ids,minlength=len(unique)); vf=np.bincount(va_ids,minlength=len(unique))
    pos=freq@(labels>0); vpos=vf@(labels>0)
    means_count=(freq@labels)/len(train); scales=np.maximum(1.,np.sqrt(means_count[active])).astype(np.float32)
    pos_weight=np.clip((len(train)-pos[active])/np.maximum(pos[active],1),1,POS_WEIGHT_MAX).astype(np.float32)
    sample=np.sort(np.random.default_rng(SEED+98).choice(len(val),min(AP_SAMPLES,len(val)),replace=False))
    device=torch.device('cuda:0' if BACKEND=='auto' and torch.cuda.is_available() else 'cpu' if BACKEND=='auto' else BACKEND)
    table=Chem.GetPeriodicTable(); active_map={int(j):i for i,j in enumerate(active)}
    meta=[dict(group_index=j,group=n,description=descs[j],train_positive=int(pos[j]),val_positive=int(vpos[j]),
               train_prevalence=float(pos[j]/len(train)),val_prevalence=float(vpos[j]/len(val)),train_max_count=int(gmax[j]),
               train_active=j in active_map,pos_weight=float(pos_weight[active_map[j]]) if j in active_map else None) for j,n in enumerate(names)]
    save_csv(OUT/'group_definitions.csv',meta)
    config=dict(models=list(MODELS),seed=SEED,fold=1,n_folds=3,outer_train=nt,outer_val=nv,train_rows=len(train),val_rows=len(val),
                train_labels=len(tr_labels),val_labels=len(np.unique(va_ids)),invalid_train=invalid_train,invalid_val=invalid_val,
                rdkit_version=rdBase.rdkitVersion,groups=names,active_groups=[names[j] for j in active],group_caps=gcaps.tolist(),
                elements=[table.GetElementSymbol(int(j)+1) for j in elem],atom_caps=acaps.tolist(),
                features='absolute500 + relative500 + standardized masses + missing flags + adduct one-hot',
                epochs=list(EPOCH_CHECKPOINTS),batch=BATCH,hidden=list(HIDDEN),lr=LR,atom_lambda=ATOM_LAMBDA,pos_weight_max=POS_WEIGHT_MAX,
                ap_samples=len(sample),ap_type='sklearn average_precision_score; common spectrum-uniform sample; groups with both classes only',
                presence_threshold=.5,device=str(device),tokenizer=False,transformer=False)
    save_json(OUT/'config.json',config); print('CONFIG',config,flush=True)
    means,stds=get_base_stats(X,train); tr=make_csr(X,train,means,stds,len(adduct_categories)); va=make_csr(X,val,means,stds,len(adduct_categories))
    curves=[]; summary=[]; detail=[]; runtime=[]
    for name in MODELS:
        t0=time.monotonic(); print('START',name,flush=True)
        run_model(name,tr,va,tr_ids,va_ids,labels,atoms,active,elem,gcaps,acaps,scales,pos_weight,sample,device,curves,summary,detail,names)
        runtime.append(dict(model=name,seconds=time.monotonic()-t0)); save_csv(OUT/'runtime.csv',runtime)
    df=pd.DataFrame(summary)
    # ★注目箇所｜選定基準を分離。存在・個数の最良条件が同じとは限らない。
    keys=['model','epoch','macro_ap','macro_f1','micro_f1','presence_exact']
    df.sort_values(['macro_ap','macro_f1'],ascending=False).to_csv(OUT/'rank_presence.csv',index=False)
    if 'count_mae_present' in df:
        df.dropna(subset=['count_mae_present']).sort_values(['count_mae_present','count_exact'],ascending=[True,False]).to_csv(OUT/'rank_count.csv',index=False)
    save_json(OUT/'runtime.json',dict(elapsed_seconds=time.monotonic()-start,device=str(device)))
    print(df.to_string(index=False),flush=True); print('FINISHED',OUT,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=CPU_THREADS): main()
