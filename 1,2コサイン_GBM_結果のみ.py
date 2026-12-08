# ============================================================
# CASMI26 セル2：コサイン検索＋勾配ブースティング（二値分類）
# 固定セル1（2003特徴量版）を先に実行する｜RDKit・トークン化不要
# 前回のコサイン.pyと同じ外側GroupKFold・質量条件を使用
# ============================================================
import os, time, json, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

# ★変更箇所｜実験設定：既知・未知の学習queryを別に作る
BACKEND = 'auto'                 # 類似度計算：TPU → GPU → CPU
N_FOLDS = 3
SEED = 42
CAL_LABELS = 5000                # 前回と同一の閾値調整ラベル数（既知・未知それぞれ）
EVAL_LABELS = 10000              # 前回と同一の最終評価ラベル数（既知・未知それぞれ）
FIT_LABELS = 15000               # 分類器学習用ラベル数（既知・未知それぞれ）
MASS_DA = 0.02
MASS_PPM = 20.0
ABS_WEIGHT = 0.5
TOP_KS = (25, 50, 100)           # ★注目箇所｜同じ学習器で再順位付けする候補数を比較
SPARSE_BUILD_ROWS = 16384
PAIR_BATCH = 4096
PROGRESS_EVERY = 1000
LGB_THREADS = 4                 # LightGBMはCPUを使用（検索のBACKENDとは独立）
N_ESTIMATORS = 200
RUN_WEIGHTED = True              # 正例の重み付けありの追加比較
RUN_LOGISTIC = False             # 任意：ロジスティック回帰も比較
SAVE_PER_QUERY = False          # ★変更箇所｜個別評価結果は任意。既定では集計結果のみ保存
OUT = Path('/kaggle/working/casmi_cosine_gbm_cv')
PARTS = (slice(3,503), slice(1003,1503))  # 絶対500＋相対500のみ

def get_device():
    """利用可能なアクセラレータを確認｜autoのみ未利用時に次へ進む。"""
    if BACKEND not in ('auto','tpu','cuda','cpu'):
        raise ValueError('BACKEND must be auto/tpu/cuda/cpu')
    if BACKEND in ('auto','tpu'):
        try:
            if importlib.util.find_spec('torch_xla') is None:
                raise ModuleNotFoundError('torch_xla')
            os.environ.setdefault('PJRT_DEVICE','TPU')
            import torch
            import torch_xla
            import torch_xla.runtime as xr
            import torch_xla.core.xla_model as xm
            if xr.device_type() != 'TPU':
                raise RuntimeError('TPU is not allocated')
            device = torch_xla.device() if hasattr(torch_xla,'device') else xm.xla_device()
            mark = torch_xla.sync if hasattr(torch_xla,'sync') else xm.mark_step
            v = torch.ones((2,2),device=device)
            mark()
            if float((v@v).cpu()[0,0]) != 2:
                raise RuntimeError('TPU smoke test failed')
            return 'tpu', device, mark
        except Exception as exc:
            print('TPU unavailable:',repr(exc),flush=True)
            if BACKEND == 'tpu':
                raise
    if BACKEND in ('auto','cuda'):
        try:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is not allocated')
            return 'cuda',torch.device('cuda:0'),lambda:None
        except Exception as exc:
            print('GPU unavailable:',repr(exc),flush=True)
            if BACKEND == 'cuda':
                raise
    return 'cpu',None,lambda:None  # CPUではPyTorch不要｜SciPyの疎行列を使用


def clean(a):
    # 強度のNaN/inf/負値を0にする｜セル1は非負強度だが異常値にも対応
    a = np.array(a,dtype=np.float32,order='C',copy=True)
    a[~np.isfinite(a)] = 0
    np.maximum(a,0,out=a)
    return a


# ============================================================
# 2. 分子ラベル単位の分割と、既知queryの取り除き
# ============================================================
class LabelRows:
    def __init__(self,codes):
        self.order = np.argsort(codes,kind='stable')  # 同じ分子のスペクトル行を連続配置
        self.count = np.bincount(codes)
        self.offset = np.r_[0,np.cumsum(self.count)]

    def sample_rows(self,labels,rng):
        # ★注目箇所｜各ラベルから1スペクトルを無作為抽出（頻出分子の過大評価を防止）
        offsets = rng.integers(0,self.count[labels])
        return self.order[self.offset[labels]+offsets]


def choose_labels(pool,rng):
    pool = rng.permutation(pool)
    if len(pool) < 2:
        raise ValueError('閾値調整と評価に分けられるラベルが不足')
    # 少数データでもテスト可能｜不足時は希望比率で分割し、両方に最低1ラベル
    n = min(len(pool), CAL_LABELS+EVAL_LABELS)
    ncal = min(CAL_LABELS,max(1,round(n*CAL_LABELS/(CAL_LABELS+EVAL_LABELS))))
    ncal = min(n-1,ncal)
    neval = min(EVAL_LABELS,n-ncal)
    return pool[:ncal],pool[ncal:ncal+neval]


def make_fold(train,val,codes,label_rows,fold):
    rng = np.random.default_rng(SEED+fold)
    known_pool = np.unique(codes[train])
    known_pool = known_pool[label_rows.count[known_pool]>=2]  # queryを抜いてもDBに同一分子が残る条件
    unknown_pool = np.unique(codes[val])                     # ★注目箇所｜この分子群はDBから全行除外
    kc,ke = choose_labels(known_pool,rng)
    uc,ue = choose_labels(unknown_pool,rng)
    chunks = []
    for split,known,labels in [('cal',True,kc),('cal',False,uc),('eval',True,ke),('eval',False,ue)]:
        rows = label_rows.sample_rows(labels,rng)
        chunks.append(pd.DataFrame({'fold':fold,'split':split,'known':known,'query_row':rows,'true_code':labels}))
    queries = pd.concat(chunks,ignore_index=True)
    # 閾値調整・評価の分子ラベルは互いに重複しない（fold内）
    assert queries.true_code.is_unique and queries.query_row.is_unique
    held = np.zeros(len(codes),dtype=bool)
    held[queries.query_row.to_numpy()] = True
    db = train[~held[train]]   # ★注目箇所｜既知queryもDBから除外（自己一致を禁止）
    db_labels = np.bincount(codes[db],minlength=len(label_rows.count))
    assert np.all(db_labels[queries.loc[queries.known,'true_code']] > 0)
    assert np.all(db_labels[queries.loc[~queries.known,'true_code']] == 0)
    assert not held[db].any()
    return db,queries


# ============================================================
# 3. 質量による検索候補の選択
# ============================================================
class MassIndex:
    def __init__(self,X,db,missing_adduct):
        self.X,self.db,self.missing_adduct = X,db,missing_adduct
        base = np.asarray(X[db,:3])  # 基本3特徴のみ取得（類似度のベクトルには混ぜない）
        self.neutral = self.make_index(db,base[:,2])
        self.precursor = {}
        for a in np.unique(base[:,1][np.isfinite(base[:,1])]):
            if a < 0 or int(a) == missing_adduct:
                continue
            mask = base[:,1] == a
            self.precursor[int(a)] = self.make_index(db[mask],base[mask,0])

    @staticmethod
    def make_index(rows,masses):
        valid = np.isfinite(masses)&(masses>0)
        masses,rows = masses[valid],rows[valid]
        order = np.argsort(masses)
        return masses[order],rows[order]

    @staticmethod
    def lookup(index,mass):
        if index is None or not np.isfinite(mass) or mass<=0:
            return np.empty(0,dtype=np.int64)
        masses,rows = index
        tol = max(MASS_DA,abs(float(mass))*MASS_PPM*1e-6)
        # 二分探索｜許容範囲の質量を持つDB行だけ抽出
        left = np.searchsorted(masses,float(mass)-tol,side='left')
        right = np.searchsorted(masses,float(mass)+tol,side='right')
        return rows[left:right]

    def candidates(self,row,mode):
        if mode == 'all':
            return self.db      # 全DB行検索｜時間・計算量が非常に大きい
        p,a,n = self.X[row,:3]
        same = self.lookup(self.precursor.get(int(a)) if np.isfinite(a) else None,p)
        neutral = self.lookup(self.neutral,n)
        # ★注目箇所｜同一adductのprecursor一致 OR 補正済みneutral mass一致
        # どちらの質量も利用不可なら候補なし｜別の条件で密かに全件検索しない
        return np.union1d(same,neutral)


def choose_threshold(cal):
    # ★注目箇所｜既知/未知のbalanced accuracy最大化（正しい分子IDかは別評価）
    # best_score=-1は候補なし/全ゼロ等なので、どの閾値でもNullとする
    known=cal.known.to_numpy(dtype=bool)
    scores=cal.best_score.to_numpy(dtype=float)
    nk,nu=int(known.sum()),int((~known).sum())
    if nk==0 or nu==0:
        raise ValueError('cal requires known and unknown')
    valid=scores>=0
    s,k=scores[valid],known[valid]
    order=np.argsort(-s,kind='stable'); s,k=s[order],k[order]
    # 全拒否を含め、実際に判定が変わる各score境界を検査｜同点なら高い閾値
    if len(s)==0:
        return 1.000001,0.5
    ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    tpr=np.cumsum(k)[ends]/nk
    fpr=np.cumsum(~k)[ends]/nu
    ba=np.r_[0.5,(tpr+1-fpr)/2]
    thresholds=np.r_[1.000001,s[ends]]
    best=int(np.argmax(ba))
    return float(thresholds[best]),float(ba[best])


def atomic_csv(df,path):
    tmp=path.with_suffix(path.suffix+'.tmp')
    df.to_csv(tmp,index=False)
    os.replace(tmp,path)


# ============================================================
# 4. 分類器学習用の内部DBとquery（外側の評価ラベルと分離）
# ============================================================
def make_fit_fold(train, outer_queries, codes, lr, fold):
    rng = np.random.default_rng(SEED + 10000 + fold)
    # ★注目箇所｜外側cal/evalの既知ラベルも内部DBから全件除外する。
    pool = np.setdiff1d(np.unique(codes[train]), outer_queries.true_code.to_numpy())
    eligible = pool[lr.count[pool] >= 2]
    nk = min(FIT_LABELS, len(eligible), len(pool)//2)
    if nk < 1:
        raise ValueError('内部学習用の既知ラベル不足')
    known = rng.choice(eligible, nk, replace=False)
    unknown_pool = np.setdiff1d(pool, known)
    unknown = rng.choice(unknown_pool, min(FIT_LABELS, len(unknown_pool)), replace=False)
    chunks = []
    for is_known, ids in [(True,known),(False,unknown)]:
        chunks.append(pd.DataFrame(dict(fold=fold,split='fit',known=is_known,
            query_row=lr.sample_rows(ids,rng),true_code=ids)))
    q = pd.concat(chunks,ignore_index=True)
    banned = np.zeros(len(lr.count),dtype=bool)
    banned[outer_queries.true_code.to_numpy()] = True
    banned[unknown] = True
    hold = np.zeros(len(codes),dtype=bool)
    hold[q.query_row.to_numpy()] = True
    db = train[~banned[codes[train]] & ~hold[train]]
    counts = np.bincount(codes[db],minlength=len(lr.count))
    assert np.all(counts[known]>0) and np.all(counts[unknown]==0)
    assert np.all(counts[outer_queries.true_code.to_numpy()]==0)
    assert not hold[db].any() and q.true_code.is_unique
    return db,q

# ============================================================
# 5. スペクトル対の数値特徴量（CPU疎行列 / GPU / TPU）
# ============================================================
def pair_stats(dot, qn, dn, overlap, qc, dc):
    # 各配列 shape=(候補対数,2)｜絶対と相対の内積・二乗ノルム・共通ピーク数
    valid = (qn>0)&(dn>0)
    cos = np.divide(dot,np.sqrt(qn)*np.sqrt(dn),out=np.zeros_like(dot),where=valid)
    cos = np.clip(cos,0,1)
    both = ABS_WEIGHT*cos[:,0]+(1-ABS_WEIGHT)*cos[:,1]
    both = np.where(((ABS_WEIGHT>0)&valid[:,0])|((ABS_WEIGHT<1)&valid[:,1]),both,-1)
    def ratio(a,b):
        return np.divide(a,b,out=np.zeros_like(a,dtype=np.float32),where=b>0)
    return np.column_stack([both,cos,valid,overlap,ratio(overlap,qc+dc-overlap),
                            ratio(overlap,qc),ratio(overlap,dc),qc,dc]).astype(np.float32)

PAIR_NAMES = ['both','abs_cos','rel_cos','abs_valid','rel_valid','abs_overlap','rel_overlap',
              'abs_jaccard','rel_jaccard','abs_query_cover','rel_query_cover',
              'abs_ref_cover','rel_ref_cover','abs_query_peaks','rel_query_peaks',
              'abs_ref_peaks','rel_ref_peaks']

class CPUFeatures:
    def __init__(self,X):
        self.X=X
        self.norm2=np.empty((len(X),2),np.float32)
        self.count=np.empty((len(X),2),np.int32)
        chunks=[[],[]]
        for lo in range(0,len(X),SPARSE_BUILD_ROWS):
            hi=min(lo+SPARSE_BUILD_ROWS,len(X))
            for j,sl in enumerate(PARTS):
                a=clean(X[lo:hi,sl])
                m=sparse.csr_matrix(a)
                chunks[j].append(m)
                self.norm2[lo:hi,j]=np.einsum('ij,ij->i',a,a)
                self.count[lo:hi,j]=np.diff(m.indptr)
            if lo%(SPARSE_BUILD_ROWS*16)==0:
                print('CSR BUILD',hi,'/',len(X),flush=True)
        self.mats=[]
        for c in chunks:
            self.mats.append(sparse.vstack(c,format='csr',dtype=np.float32)); c.clear()
        print('CSR MiB:',sum(m.data.nbytes+m.indices.nbytes+m.indptr.nbytes for m in self.mats)/1024**2,flush=True)

    def score(self,q,rows):
        dots=[]; overlaps=[]
        for m,sl in zip(self.mats,PARTS):
            a=clean(self.X[q,sl]); sub=m[rows]
            dots.append(sub@a)
            # 非ゼロのみの積｜一致ピークの個数（強度は使わない）
            mask=sub.copy(); mask.data.fill(1)
            overlaps.append(mask@(a>0).astype(np.float32))
        d=np.column_stack(dots)
        return pair_stats(d,np.broadcast_to(self.norm2[q],d.shape),self.norm2[rows],
            np.column_stack(overlaps),np.broadcast_to(self.count[q],d.shape),self.count[rows])

class AccelFeatures:
    def __init__(self,X,kind,device,mark):
        import torch
        self.X,self.kind,self.device,self.mark,self.torch=X,kind,device,mark,torch
    def score(self,q,rows):
        n=len(rows); t=self.torch
        # TPUは固定shapeで計算｜GPUは可変長batch。学習器はCPU。
        a=np.concatenate([clean(self.X[q,sl]) for sl in PARTS]).reshape(1,2,500)
        b=np.concatenate([clean(self.X[rows,sl]) for sl in PARTS],axis=1).reshape(n,2,500)
        if self.kind=='tpu' and n<PAIR_BATCH:
            b=np.pad(b,((0,PAIR_BATCH-n),(0,0),(0,0)))
        with t.no_grad():
            a=t.from_numpy(a).to(self.device); b=t.from_numpy(b).to(self.device)
            dot=(a*b).sum(-1); qn=(a*a).sum(-1).expand_as(dot); dn=(b*b).sum(-1)
            overlap=((a>0)&(b>0)).sum(-1); qc=(a>0).sum(-1).expand_as(dot); dc=(b>0).sum(-1)
            z=t.cat([dot,qn,dn,overlap,qc,dc],dim=1)
            self.mark(); z=z.cpu().numpy()[:n]
        return pair_stats(*np.split(z,6,axis=1))

# ============================================================
# 6. 分子単位の集約・候補抽出
# ============================================================
BASIC = ['both_max','abs_cos','rel_cos','abs_max','rel_max','cos_rank','gap_to_top',
         'gap_to_next','precursor_error','neutral_error','same_adduct','precursor_valid','neutral_valid']
EXTRA = ['both_mean','both_std','both_top3_mean','abs_mean','rel_mean','n_mass_refs','n_db_refs',
         'n_mass_labels','n_mass_spectra','abs_valid','rel_valid','abs_overlap','rel_overlap',
         'abs_jaccard','rel_jaccard','abs_query_cover','rel_query_cover','abs_ref_cover','rel_ref_cover',
         'abs_query_peaks','rel_query_peaks','abs_ref_peaks','rel_ref_peaks','cos_top_gap']
FEATURES = BASIC+EXTRA
META = ['query_id','candidate_code','reference_row','target']

def make_candidates(engine,index,q,codes,db_counts,missing):
    # ★注目箇所｜質量候補内を同じboth500で検索し、分子ごとに最大値を集約する。
    rows=index.candidates(int(q.query_row),'mass')
    labels=codes[rows]
    nlabels=len(np.unique(labels)); available=bool(np.any(labels==q.true_code))
    info=(len(rows),nlabels,available)
    if not len(rows): return None,info
    stats=np.concatenate([engine.score(int(q.query_row),rows[i:i+PAIR_BATCH])
                          for i in range(0,len(rows),PAIR_BATCH)])
    ok=stats[:,0]>=0
    if not ok.any(): return None,info
    rows,labels,stats=rows[ok],labels[ok],stats[ok]
    # ラベル内はboth降順、同点は参照行番号昇順。代表はboth最大の参照スペクトル。
    order=np.lexsort((rows,-stats[:,0],labels))
    rows,labels,stats=rows[order],labels[order],stats[order]
    starts=np.r_[0,np.flatnonzero(labels[1:]!=labels[:-1])+1]
    ends=np.r_[starts[1:],len(labels)]; counts=ends-starts
    group_labels=labels[starts]; best=stats[starts,0]
    # 分子ごとの候補順位｜前回と同じスコア、同点はラベルID昇順
    pick=np.lexsort((group_labels,-best))[:max(TOP_KS)]
    st=starts[pick]; chosen=group_labels[pick]; rep=rows[st]; cnt=counts[pick]
    a=stats[st]; n=len(st)
    f={name:a[:,i] for i,name in enumerate(PAIR_NAMES) if i>0}
    f['both_max']=a[:,0]
    f['abs_max']=np.maximum.reduceat(stats[:,1],starts)[pick]
    f['rel_max']=np.maximum.reduceat(stats[:,2],starts)[pick]
    f['both_mean']=(np.add.reduceat(stats[:,0].astype(np.float64),starts)[pick]/cnt)
    sq=np.add.reduceat(stats[:,0].astype(np.float64)**2,starts)[pick]/cnt
    f['both_std']=np.sqrt(np.maximum(0,sq-f['both_mean']**2))
    f['abs_mean']=np.add.reduceat(stats[:,1],starts)[pick]/cnt
    f['rel_mean']=np.add.reduceat(stats[:,2],starts)[pick]/cnt
    top3=np.zeros(n,np.float32)
    for j in range(3):
        use=cnt>j; top3[use]+=stats[st[use]+j,0]
    f['both_top3_mean']=top3/np.minimum(cnt,3)
    f['n_mass_refs']=cnt; f['n_db_refs']=db_counts[chosen]
    f['n_mass_labels']=np.full(n,nlabels); f['n_mass_spectra']=np.full(n,info[0])
    f['cos_rank']=np.arange(1,n+1); f['gap_to_top']=a[0,0]-a[:,0]
    f['gap_to_next']=np.r_[a[:-1,0]-a[1:,0],np.nan]
    f['cos_top_gap']=np.full(n,a[0,0]-a[1,0] if n>1 else np.nan)
    # 質量誤差は同一adductのprecursor・有効neutralに限定｜NaNと有効フラグを保持
    p,ad,neutral=index.X[int(q.query_row),:3]; refs=np.asarray(index.X[rep,:3])
    same=(refs[:,1]==ad)&np.isfinite(ad)&(ad>=0)&(ad!=missing)
    pv=same&np.isfinite(p)&(p>0)&np.isfinite(refs[:,0])&(refs[:,0]>0)
    nv=np.isfinite(neutral)&(neutral>0)&np.isfinite(refs[:,2])&(refs[:,2]>0)
    f['same_adduct']=same; f['precursor_valid']=pv; f['neutral_valid']=nv
    f['precursor_error']=np.where(pv,np.abs(refs[:,0]-p),np.nan)
    f['neutral_error']=np.where(nv,np.abs(refs[:,2]-neutral),np.nan)
    # 候補ID・正解ラベルは管理用のみ｜GBMに入力しない
    meta=np.column_stack([np.full(n,q.query_id),chosen,rep,(chosen==q.true_code)&q.known]).astype(np.int32)
    return (meta,np.column_stack([f[k] for k in FEATURES]).astype(np.float32)),info


def build_table(engine,index,queries,codes,missing,tag):
    q=queries.reset_index(drop=True).copy(); q['query_id']=np.arange(len(q),dtype=np.int32)
    db_counts=np.bincount(codes[index.db],minlength=int(codes.max())+1)
    chunks=[]; meta=[]; info=[]; start=time.monotonic()
    for j,row in enumerate(q.itertuples(index=False),1):
        found,i=make_candidates(engine,index,row,codes,db_counts,missing); info.append(i)
        if found is not None:
            m,f=found; meta.append(m); chunks.append(f)
        if j%PROGRESS_EVERY==0 or j==len(q):
            print(tag,j,'/',len(q),'queries',round(time.monotonic()-start,1),'s',flush=True)
    m=np.concatenate(meta) if meta else np.empty((0,len(META)),np.int32)
    f=np.concatenate(chunks) if chunks else np.empty((0,len(FEATURES)),np.float32)
    table=pd.concat([pd.DataFrame(m,columns=META),pd.DataFrame(f,columns=FEATURES)],axis=1)
    del meta,chunks,m,f
    q[['n_candidate_spectra','n_candidate_labels','true_in_candidates']]=pd.DataFrame(info,index=q.index)
    q['true_in_candidates']=q.true_in_candidates.astype(bool)
    assert not table.loc[~q.known.to_numpy()[table.query_id.to_numpy()],'target'].any()
    assert not table.duplicated(['query_id','candidate_code']).any()
    return q,table,time.monotonic()-start


# ============================================================
# 7. 二値分類器の学習（クエリ・候補分子の組が1標本）
# ============================================================
def train_models(table,eval_table,fold_dir):
    import lightgbm as lgb
    y=table.target.to_numpy(); npos=int(y.sum()); nneg=len(y)-npos
    if not npos or not nneg: raise ValueError('二値分類の正例または負例がない')
    print('FIT pairs:',len(y),'positive:',npos,'negative:',nneg,flush=True)
    specs=[('gbm_basic',BASIC,1.0),('gbm_full',FEATURES,1.0)]
    if RUN_WEIGHTED: specs.append(('gbm_weighted',FEATURES,nneg/npos))
    preds={}; importance=[]; runtimes={}
    for name,cols,w in specs:
        start=time.monotonic()
        model=lgb.LGBMClassifier(objective='binary',n_estimators=N_ESTIMATORS,learning_rate=.05,
            num_leaves=31,min_child_samples=30,reg_lambda=1.,scale_pos_weight=w,
            random_state=SEED,n_jobs=LGB_THREADS,verbosity=-1,device_type='cpu',force_col_wise=True)
        model.fit(table[cols],y)
        preds[name]=model.predict_proba(eval_table[cols])[:,1] if len(eval_table) else np.empty(0)
        # ★変更箇所｜学習済みモデルは保存しない。推論と重要度集計にのみ使用
        importance.extend(dict(model=name,feature=c,gain=float(g),split=int(s)) for c,g,s in zip(cols,
            model.booster_.feature_importance('gain'),model.booster_.feature_importance('split')))
        runtimes[name]=time.monotonic()-start
        print('FIT FINISHED',name,round(runtimes[name],1),'s',flush=True)
    if RUN_LOGISTIC:
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        start=time.monotonic(); model=make_pipeline(SimpleImputer(strategy='constant',fill_value=0),
            StandardScaler(),LogisticRegression(max_iter=300,random_state=SEED))
        model.fit(table[FEATURES],y)
        preds['logistic']=model.predict_proba(eval_table[FEATURES])[:,1] if len(eval_table) else np.empty(0)
        runtimes['logistic']=time.monotonic()-start  # ★変更箇所｜モデルの保存は行わない
    atomic_csv(pd.DataFrame(importance),fold_dir/'feature_importance.csv')
    return preds,runtimes

# ============================================================
# 8. 再順位付けと閾値評価（候補なしのqueryも必ず分母に含める）
# ============================================================
def rank_queries(queries,table,scores,k,model):
    q=queries.copy(); n=len(q)
    selected=table.cos_rank.to_numpy()<=k
    ids=table.query_id.to_numpy()[selected]; labels=table.candidate_code.to_numpy()[selected]
    target=table.target.to_numpy()[selected]; s=np.asarray(scores,dtype=np.float64)[selected]
    if not np.isfinite(s).all(): raise ValueError('nonfinite model scores')
    order=np.lexsort((labels,-s,ids))
    ids,labels,target,s=ids[order],labels[order],target[order],s[order]
    best=np.full(n,-1,np.int32); best_score=np.full(n,-1.,np.float64)
    rank=np.zeros(n,np.int32); retrieved=np.zeros(n,bool); n_ranked=np.zeros(n,np.int32)
    if len(ids):
        starts=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1]; ends=np.r_[starts[1:],len(ids)]
        best[ids[starts]]=labels[starts]; best_score[ids[starts]]=s[starts]
        n_ranked[ids[starts]]=ends-starts
        rr=np.arange(len(ids))-np.repeat(starts,ends-starts)+1
        pos=target==1; rank[ids[pos]]=rr[pos]; retrieved[ids[pos]]=True
    q['model']=model; q['candidate_k']=k; q['n_ranked']=n_ranked
    q['best_code']=best; q['best_score']=best_score; q['rank']=rank
    q['top1_exact']=rank==1; q['true_in_top_k']=retrieved
    q['recall25']=(rank>0)&(rank<=25)
    q['rr25']=np.divide(1.,rank,out=np.zeros(n),where=q.recall25.to_numpy())
    return q


def e2e_threshold(cal):
    # ★注目箇所｜既知は正解IDを受理した場合のみ加点、未知は拒否で加点。
    k=cal.known.to_numpy(bool); s=cal.best_score.to_numpy(float)
    correct=cal.top1_exact.to_numpy(bool)
    ok=s>=0; s,k0,c=s[ok],k[ok],correct[ok]
    if not len(s): return 1.000001,.5
    order=np.argsort(-s,kind='stable'); s,k0,c=s[order],k0[order],c[order]
    ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    ba=np.r_[.5,(np.cumsum(k0&c)[ends]/k.sum()+1-np.cumsum(~k0)[ends]/(~k).sum())/2]
    j=int(np.argmax(ba)); return float(np.r_[1.000001,s[ends]][j]),float(ba[j])


def evaluate_ranked(q,objective):
    cal=q[q.split=='cal']; e=q[q.split=='eval'].copy()
    tau,cal_metric=(choose_threshold(cal) if objective=='detection' else e2e_threshold(cal))
    e['threshold_objective']=objective; e['threshold']=tau
    e['accepted']=(e.best_score>=0)&(e.best_score>=tau)
    e['pred_code']=np.where(e.accepted,e.best_code,-1)
    e['output_correct']=np.where(e.known,e.pred_code==e.true_code,~e.accepted)
    k=e[e.known]; u=e[~e.known]
    ka=float(k.output_correct.mean()); ur=float((~u.accepted).mean()); kr=float(k.accepted.mean())
    metric=dict(fold=int(e.fold.iloc[0]),model=e.model.iloc[0],candidate_k=int(e.candidate_k.iloc[0]),
        threshold_objective=objective,threshold=tau,cal_objective_value=cal_metric,
        n_known=len(k),n_unknown=len(u),known_top1_exact=float(k.top1_exact.mean()),
        known_mrr25=float(k.rr25.mean()),known_recall25=float(k.recall25.mean()),
        known_retrieval_recall_k=float(k.true_in_top_k.mean()),known_candidate_recall=float(k.true_in_candidates.mean()),
        known_accept_rate=kr,known_correct_accept_rate=ka,unknown_reject_rate=ur,
        unknown_false_accept_rate=1-ur,known_false_reject_rate=1-kr,
        detection_balanced_accuracy=(kr+ur)/2,end_to_end_balanced_accuracy=(ka+ur)/2,
        roc_auc=float(roc_auc_score(e.known,e.best_score)),mean_ranked_candidates=float(e.n_ranked.mean()))
    return metric,e


def save_summary(metrics):
    frame=pd.DataFrame(metrics); atomic_csv(frame,OUT/'fold_metrics.csv')
    keys=['model','candidate_k','threshold_objective']
    cols=[c for c in frame.select_dtypes(include='number') if c not in ['fold','candidate_k']]
    grouped=frame.groupby(keys,sort=False)
    summary=grouped[cols].agg(['mean','std']); summary.columns=['_'.join(c) for c in summary.columns]
    summary=summary.reset_index(); summary['folds_completed']=grouped.size().to_numpy()
    atomic_csv(summary,OUT/'cv_summary.csv')
    # 前回と同じK=25のコサインを基準とし、各Foldの改善幅を計算する。
    fields=['known_top1_exact','known_mrr25','known_recall25','roc_auc','known_correct_accept_rate',
            'unknown_reject_rate','end_to_end_balanced_accuracy']
    base=frame[(frame.model=='cosine')&(frame.candidate_k==25)][['fold','threshold_objective']+fields]
    d=frame.merge(base,on=['fold','threshold_objective'],suffixes=('','_baseline'),validate='many_to_one')
    for col in fields: d['delta_'+col]=d[col]-d[col+'_baseline']
    atomic_csv(d[['fold']+keys+['delta_'+c for c in fields]],OUT/'paired_deltas.csv')
    return summary

# ============================================================
# 9. 実行：固定セル1の変数を再利用、3 Foldを一度に実行
# ============================================================
def main():
    assert all(k in globals() for k in ('x_train','y_train','top_mz1000','top_loss1000','adduct_categories')), '先に2003特徴版のセル1を実行'
    assert x_train.shape==(len(y_train),2003) and len(top_mz1000)==len(top_loss1000)==1000
    assert N_FOLDS>=2 and min(FIT_LABELS,CAL_LABELS,EVAL_LABELS)>0
    assert 25 in TOP_KS and min(TOP_KS)>0 and len(set(TOP_KS))==len(TOP_KS)
    assert MASS_DA>=0 and MASS_PPM>=0 and 0<=ABS_WEIGHT<=1
    # 最初にLightGBM確認｜数十分の検索後に依存関係で停止しないようにする。
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise RuntimeError('LightGBMが必要です。未導入時は学習前に %pip install lightgbm を実行してください。') from exc
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'config.json').exists():
        raise RuntimeError(f'{OUT} に既存実験あり。別のOUTを指定するか旧結果を保存してから削除してください。')
    start=time.monotonic(); X=x_train
    codes,labels=pd.factorize(pd.Series(y_train,dtype='string'),sort=True)
    if (codes<0).any() or any(not str(v).strip() for v in labels): raise ValueError('欠損/空SMILES')
    codes=codes.astype(np.int32); lr=LabelRows(codes)
    kind,device,mark=get_device()
    print('DEVICE:',kind,device,'｜LightGBM: CPU',lgb.__version__,'｜labels:',len(labels),flush=True)
    config=dict(backend_requested=BACKEND,backend_used=kind,gbm_device='cpu',folds=N_FOLDS,seed=SEED,
        fit_labels=FIT_LABELS,cal_labels=CAL_LABELS,eval_labels=EVAL_LABELS,top_ks=list(TOP_KS),
        mass_da=MASS_DA,mass_ppm=MASS_PPM,abs_weight=ABS_WEIGHT,n_estimators=N_ESTIMATORS,
        weighted=RUN_WEIGHTED,logistic=RUN_LOGISTIC,save_candidates=False,save_models=False,
        save_per_query=SAVE_PER_QUERY,n_labels=len(labels),
        basic_features=BASIC,full_features=FEATURES,bin_selection='fixed cell1 global; not refit',
        outer_split='same as cosine.py (same sklearn version and input order)',
        inner_split='outer train minus outer query labels and inner unknown labels; remove fit known query rows',
        fit_k=max(TOP_KS),ranking='max both500 per label, then candidate binary classifier',
        k_comparison='restrict prediction to first K cosine candidates; features and fitted model shared across K',
        threshold_objectives=['detection','end_to_end'],score_calibration='none; threshold fit on cal only')
    (OUT/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    if SAVE_PER_QUERY:  # ★変更箇所｜個別結果を読むためのラベル対応表も必要時だけ保存
        atomic_csv(pd.DataFrame({'label_code':np.arange(len(labels)),'smiles':labels}),OUT/'label_map.csv')
    atomic_csv(pd.DataFrame({'rank':np.arange(1,501),'abs_mz':top_mz1000[:500],'rel_loss':top_loss1000[:500]}),OUT/'feature_bins.csv')
    missing=list(adduct_categories).index('__MISSING__') if '__MISSING__' in adduct_categories else -1
    engine=CPUFeatures(X) if kind=='cpu' else AccelFeatures(X,kind,device,mark)
    metrics=[]; runtime=[]
    import gc
    for fold,(train,val) in enumerate(GroupKFold(n_splits=N_FOLDS).split(np.empty((len(X),0)),groups=codes),1):
        fold_dir=OUT/f'fold_{fold}'; fold_dir.mkdir(exist_ok=True)
        outer_db,outer_q=make_fold(train,val,codes,lr,fold)
        inner_db,inner_q=make_fit_fold(train,outer_q,codes,lr,fold)
        print('FOLD',fold,'FIT queries:',len(inner_q),'inner DB:',len(inner_db),'CAL/EVAL queries:',len(outer_q),'outer DB:',len(outer_db),flush=True)
        # ★変更箇所｜DB行番号や学習用分割は保存せず、メモリ上だけで使用
        index=MassIndex(X,inner_db,missing)
        fit_q,fit_pairs,fit_sec=build_table(engine,index,inner_q,codes,missing,f'FOLD {fold} FIT SEARCH')
        del index
        # ★変更箇所｜学習ペア・学習分割の保存なし
        index=MassIndex(X,outer_db,missing)
        eval_q,eval_pairs,eval_sec=build_table(engine,index,outer_q,codes,missing,f'FOLD {fold} CAL/EVAL SEARCH')
        del index
        # ★変更箇所｜評価候補ペア・評価分割の保存なし
        preds,times=train_models(fit_pairs,eval_pairs,fold_dir)
        del fit_pairs,fit_q; gc.collect()
        preds={'cosine':eval_pairs.both_max.to_numpy(),**preds}
        # ★変更箇所｜候補ごとの予測スコアは保存しない
        detailed=[]; fm=[]
        for name,s in preds.items():
            for k in TOP_KS:
                ranked=rank_queries(eval_q,eval_pairs,s,k,name)
                for obj in ['detection','end_to_end']:
                    metric,detail=evaluate_ranked(ranked,obj); fm.append(metric)
                    if SAVE_PER_QUERY: detailed.append(detail)  # ★変更箇所｜任意で個別評価を保持
        frame=pd.DataFrame(fm); atomic_csv(frame,fold_dir/'metrics.csv')
        if SAVE_PER_QUERY:  # ★変更箇所｜必要な場合のみ最終評価の個別結果を保存
            pd.concat(detailed,ignore_index=True).to_csv(fold_dir/'per_query.csv.gz',index=False,compression='gzip')
        metrics.extend(fm); save_summary(metrics)
        runtime.append(dict(fold=fold,fit_search_seconds=fit_sec,cal_eval_search_seconds=eval_sec,model_seconds=times))
        (OUT/'runtime.json').write_text(json.dumps(dict(backend=kind,seconds=time.monotonic()-start,folds=runtime),indent=2),encoding='utf-8')
        print(frame[frame.threshold_objective=='detection'][['model','candidate_k','known_top1_exact','known_retrieval_recall_k','known_recall25','roc_auc','known_correct_accept_rate','unknown_reject_rate','end_to_end_balanced_accuracy']].to_string(index=False),flush=True)
        del eval_pairs,eval_q,preds,detailed,frame,ranked,detail; gc.collect()
    print('FINISHED',OUT,flush=True)

if __name__=='__main__':
    main()
