# CASMI26 セル2：原子数予測モデル比較＋質量制約（結果のみ保存）
# 固定セル1（2003特徴版）実行後、このファイル全体をセル2に貼り付ける。
# Transformer・BPE・提出ファイル生成は行わない。
import os, sys, time, json, gc, random, importlib.util, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

# ============================================================
# 1. 実験条件
# ============================================================
SEED = 42
OUT = Path('/kaggle/working/casmi_atom_regression_mass_cv')
MODELS = ('ridge', 'lightgbm', 'mlp_ce', 'mlp_mse', 'mlp_mae', 'mlp_huber', 'mlp_huber_mass', 'mlp_huber_noH_mass')  # ★変更箇所｜実行するモデル
BACKEND = 'auto'                 # auto: GPU優先、利用不可ならCPU。TPUは対象外
TRAIN_LIMIT = None              # None：外側第1 Foldの全学習行
VAL_LIMIT = None                # None：外側第1 Foldの全検証行
SEARCH_SAMPLES = 1024           # ★変更箇所｜離散組合せ探索を実施する共通固定検証サンプル
SEARCH_BEAM = 384               # 探索途中に保持する候補数（近似探索）
SEARCH_RADIUS = 2               # 予測値近傍の整数±2。候補0も保持
SEARCH_TOP = 25
MASS_DA = 0.02                  # 質量許容誤差の下限（Da）
MASS_PPM = 20.0                 # 質量許容誤差（ppm）。max(MASS_DA, ppm×M)
MASS_LAMBDA = 10.0              # ★変更箇所｜相対質量誤差の二乗への重み
EPOCH_CHECKPOINTS = (5, 10, 20)  # 一つの学習を継続し各時点で評価（再学習なし）
BATCH = 1024
PRED_BATCH = 8192
BUILD_BATCH = 16384
HIDDEN = (512, 256)
LR = 1e-3
WEIGHT_DECAY = 1e-4
RIDGE_ALPHA = 10.0
LGB_ROUNDS = 150
LGB_LEAVES = 31
LGB_MIN_LEAF = 100
CPU_THREADS = min(4, os.cpu_count() or 1)
# 固定セル1で中性質量が定義されるAdduct。未知・その他のAdductは制約なし。
SUPPORTED_ADDUCTS = ('[M+H]+', '[M-H]-', '[M+Na]+', '[M+K]+', '[M+NH4]+')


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


# ============================================================
# 2. 教師データ・特徴量（全dense行列は作らない）
# ============================================================
def extract_counts(unique):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.error'); RDLogger.DisableLog('rdApp.warning')
    counts = np.zeros((len(unique), 118), dtype=np.int32)
    valid = np.ones(len(unique), dtype=bool)
    isotope = np.zeros(len(unique), dtype=bool)
    for j, s in enumerate(unique):
        try:
            mol = Chem.MolFromSmiles(str(s))
            if mol is None or mol.GetNumAtoms() == 0: raise ValueError('invalid SMILES')
            for atom in mol.GetAtoms():
                z = atom.GetAtomicNum()
                if not 1 <= z <= 118: raise ValueError('unsupported element')
                counts[j, z-1] += 1
                if z != 1: counts[j, 0] += atom.GetTotalNumHs(includeNeighbors=False)  # ★注目箇所｜暗黙HとブラケットHも数える
                isotope[j] |= bool(atom.GetIsotope())
        except Exception:
            counts[j] = 0; valid[j] = False
        if (j+1) % 50000 == 0: print('ATOM LABELS', j+1, '/', len(unique), flush=True)
    return counts, valid, isotope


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


def observed_mass(X, rows, categories):
    m = np.asarray(X[rows, 2], dtype=np.float64)
    ad = np.asarray(X[rows, 1], dtype=np.float64)
    supported = np.flatnonzero(np.isin(np.asarray(categories, dtype=str), SUPPORTED_ADDUCTS))
    ok = np.isfinite(m) & (m > 0) & np.isin(ad, supported)
    return np.where(ok, m, np.nan)


def tolerance(m): return np.maximum(MASS_DA, np.abs(m)*MASS_PPM*1e-6)


def clip_counts(x, caps):
    return np.clip(np.nan_to_num(x, nan=0, posinf=0, neginf=0), 0, caps).astype(np.float32)


def rounded(x, caps): return np.rint(clip_counts(x, caps)).astype(np.int32)


# ============================================================
# 3. 機械学習モデル
# ============================================================
class AtomMLP(nn.Module):
    def __init__(self, d, caps, mode, h_index):
        super().__init__(); self.mode = mode; self.h_index = h_index
        self.widths = [int(x)+1 for x in caps]
        self.keep = [i for i in range(len(caps)) if mode != 'mlp_huber_noH_mass' or i != h_index]
        self.body = nn.Sequential(nn.Linear(d, HIDDEN[0]), nn.GELU(), nn.LayerNorm(HIDDEN[0]),
                                  nn.Linear(HIDDEN[0], HIDDEN[1]), nn.GELU(), nn.LayerNorm(HIDDEN[1]))
        self.head = nn.Linear(HIDDEN[1], sum(self.widths) if mode == 'mlp_ce' else len(self.keep))
    def forward(self, x):
        out = self.head(self.body(x))
        return out if self.mode == 'mlp_ce' else F.softplus(out)  # ★注目箇所｜回帰は非負の連続値


def train_mlp(name, tr, va, ytr, yva, mtr, mva, train_mass_ok, masses, caps, scales, h, device, on_result, curves, h_fallback, sample):
    seed_all(); model = AtomMLP(tr.shape[1], caps, name, h).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    mt = torch.tensor(masses, dtype=torch.float32, device=device)
    st = torch.tensor(scales, dtype=torch.float32, device=device)
    kt = torch.tensor(model.keep, dtype=torch.long, device=device)
    ct = torch.tensor(caps, dtype=torch.float32, device=device)
    for epoch in range(1, max(EPOCH_CHECKPOINTS)+1):
        t0 = time.monotonic(); model.train(); order = np.random.default_rng(SEED+epoch).permutation(len(ytr))
        total = 0.; atom_total = 0.; mass_total = 0.
        for sl in batches(len(order), BATCH):
            ix = order[sl]
            x = torch.as_tensor(tr[ix].toarray(), device=device)
            y = torch.as_tensor(ytr[ix], dtype=torch.float32, device=device)
            mass = torch.as_tensor(np.nan_to_num(mtr[ix], nan=1.), dtype=torch.float32, device=device)
            good = torch.as_tensor(train_mass_ok[ix], device=device)
            opt.zero_grad(set_to_none=True); z = model(x)
            mass_loss = z.new_zeros(())
            if name == 'mlp_ce':
                atom_loss = torch.stack([F.cross_entropy(a, y[:, j].long()) for j, a in enumerate(z.split(model.widths, dim=1))]).mean()
            else:
                # 出力を学習側から求めた元素別スケールで戻す。各元素の誤差を同スケールで比較する。
                pred = z*st[kt]; err = (pred-y[:, kt])/st[kt]
                if name == 'mlp_mse': atom_loss = err.square().mean()
                elif name == 'mlp_mae': atom_loss = err.abs().mean()
                else: atom_loss = F.smooth_l1_loss(err, torch.zeros_like(err))
                if name == 'mlp_huber_mass':
                    # ★注目箇所｜教師分子式と観測質量が整合する学習行だけ質量誤差を追加。
                    relative = ((pred*mt).sum(dim=1)-mass)/mass.clamp_min(1.)
                    mass_loss = (relative.square()*good).sum()/good.sum().clamp_min(1)
                elif name == 'mlp_huber_noH_mass':
                    # ★注目箇所｜Hは出力せず質量から逆算。正しいHとの差を補助損失にする。
                    heavy_mass = (pred*mt[kt]).sum(dim=1)
                    h_est = (mass-heavy_mass)/mt[h]
                    h_err = (h_est-y[:, h])/st[h]
                    h_loss = F.smooth_l1_loss(h_err, torch.zeros_like(h_err), reduction='none')
                    mass_loss = (h_loss*good).sum()/good.sum().clamp_min(1)
            loss = atom_loss + (MASS_LAMBDA if name == 'mlp_huber_mass' else 1.)*mass_loss
            loss.backward(); opt.step()
            n = len(ix); total += float(loss.detach())*n; atom_total += float(atom_loss.detach())*n; mass_total += float(mass_loss.detach())*n
        rec = dict(model=name, epoch=epoch, train_loss=total/len(ytr), atom_loss=atom_total/len(ytr), mass_loss=mass_total/len(ytr), seconds=time.monotonic()-t0)
        curves.append(rec); save_csv(OUT/'learning_curve.csv', curves); print('TRAIN', rec, flush=True)
        if epoch in EPOCH_CHECKPOINTS:
            expected, mode, logp = predict_mlp(model, va, mva, masses, caps, scales, h, device, h_fallback, sample)
            on_result(name, epoch, expected, mode, logp)
            del expected, mode, logp
    del model, opt; gc.collect()
    if device.type == 'cuda': torch.cuda.empty_cache()


@torch.no_grad()
def predict_mlp(model, data, mass, masses, caps, scales, h, device, h_fallback, sample):
    model.eval(); out = np.empty((data.shape[0], len(caps)), np.float32)
    mode = np.empty_like(out) if model.mode == 'mlp_ce' else None
    logp = np.empty((len(sample), sum(model.widths)), dtype=np.float32) if mode is not None else None
    for sl in batches(data.shape[0], PRED_BATCH):
        z = model(torch.as_tensor(data[sl].toarray(), device=device))
        if model.mode == 'mlp_ce':
            log_parts = [a.float().log_softmax(dim=1) for a in z.split(model.widths, dim=1)]
            parts = [a.exp() for a in log_parts]
            # 分布を保持するのは探索用の固定サンプルのみ。ファイル保存は行わない。
            left, right = np.searchsorted(sample, [sl.start, sl.stop])
            if right > left:
                ix = torch.as_tensor(sample[left:right]-sl.start, device=device, dtype=torch.long)
                logp[left:right] = torch.cat([a[ix] for a in log_parts], dim=1).cpu().numpy()
            out[sl] = torch.stack([(p*torch.arange(p.shape[1], device=device)).sum(dim=1) for p in parts], dim=1).cpu().numpy()
            mode[sl] = torch.stack([p.argmax(dim=1) for p in parts], dim=1).cpu().numpy()
        else:
            keep = model.keep; values = z.cpu().numpy()*scales[keep]
            if model.mode == 'mlp_huber_noH_mass':
                part = np.zeros((len(values), len(caps)), dtype=np.float32); part[:, keep] = values
                # 未対応Adductでは学習側のH平均を代入。別の指標で対応データのみも評価する。
                m = mass[sl]; part[:, h] = np.where(np.isfinite(m), (m-values@masses[keep])/masses[h], h_fallback)
                out[sl] = part
            else: out[sl] = values
    return clip_counts(out, caps), mode, logp


def fit_ridge(tr, va, y, caps):
    # CPU・疎行列・多出力Ridge。切片あり。全学習件数を利用。
    with threadpool_limits(limits=CPU_THREADS):
        model = Ridge(alpha=RIDGE_ALPHA, solver='lsqr', tol=1e-3, max_iter=200)
        model.fit(tr, y.astype(np.float32))
        pred = model.predict(va)
    print('RIDGE iterations', getattr(model, 'n_iter_', None), flush=True)
    return clip_counts(pred, caps)


def fit_lightgbm(tr, va, y, caps, elements):
    import lightgbm as lgb
    # CPU・元素ごとに回帰木を学習。ビン化Datasetを一度だけ構築して再利用する。
    params = dict(objective='regression', metric='None', learning_rate=0.05, num_leaves=LGB_LEAVES,
                  min_data_in_leaf=LGB_MIN_LEAF, max_bin=63, num_threads=CPU_THREADS, verbosity=-1,
                  seed=SEED, force_col_wise=True, feature_pre_filter=False, zero_as_missing=False)
    ds = lgb.Dataset(tr, label=y[:, 0].astype(np.float32), params=params, free_raw_data=True).construct()
    out = np.empty((va.shape[0], len(caps)), dtype=np.float32)
    for j, e in enumerate(elements):
        t0 = time.monotonic(); target = y[:, j].astype(np.float32)
        if target.min() == target.max(): out[:, j] = target[0]
        else:
            ds.set_label(target); model = lgb.train(params, ds, num_boost_round=LGB_ROUNDS)
            for sl in batches(va.shape[0], 32768): out[sl, j] = model.predict(va[sl], num_threads=CPU_THREADS)
            del model
        print('LIGHTGBM', e, 'seconds', time.monotonic()-t0, flush=True)
    del ds; gc.collect()
    return clip_counts(out, caps)


# ============================================================
# 4. 質量制約：全検証行向けの安価な補正
# ============================================================
def hydrogen_inverse(pred, m, masses, caps, h):
    # 重元素を整数化し、Hだけ質量から逆算。負数・上限超過は元の候補へ戻す。
    out = rounded(pred, caps); heavy = out@masses-out[:, h]*masses[h]
    hn = np.rint((m-heavy)/masses[h]); ok = np.isfinite(hn)&(hn>=0)&(hn<=caps[h])
    out[ok, h] = hn[ok].astype(np.int32)
    return out, ok


def mass_projection(pred, m, masses, caps, scales, h):
    # ★注目箇所｜連続値の重み付き二乗距離最小化：0<=n<=cap, m^T n=M。
    # n_i=clip(pred_i + lambda*s_i^2*m_i, 0, cap_i) を二分探索で求める。
    result = pred.copy(); active = np.isfinite(m)&(m>0)&(m<=caps@masses)
    for sl in batches(len(m), 32768):
        a = active[sl]
        if not a.any(): continue
        p = pred[sl][a].astype(np.float64); target = m[sl][a]
        w = scales.astype(np.float64)**2*masses
        lo = (-p/w).min(axis=1)-1.; hi = ((caps-p)/w).max(axis=1)+1.
        for _ in range(32):
            mid = (lo+hi)*0.5; v = np.clip(p+mid[:, None]*w, 0., caps)
            below = v@masses<target; lo = np.where(below, mid, lo); hi = np.where(below, hi, mid)
        v = np.clip(p+((lo+hi)*0.5)[:, None]*w, 0., caps)
        sub = result[sl]; sub[a] = v; result[sl] = sub
    integer, h_ok = hydrogen_inverse(result, m, masses, caps, h)
    return integer, active & h_ok, result


# ============================================================
# 5. 質量制約付き離散候補探索（固定1024件）
# ============================================================
def dbe_valid(candidates, elements):
    # CHNO＋ハロゲンの通常の中性閉殻分子だけにDBE条件を適用。
    # P/S/B/Si/金属などを含む候補は制約の適用外として通す。
    idx = {e:i for i,e in enumerate(elements)}
    other = [i for i,e in enumerate(elements) if e not in ('C','H','N','O','F','Cl','Br','I')]
    applicable = (candidates[:, other]==0).all(axis=1) if other else np.ones(len(candidates), bool)
    def n(e): return candidates[:, idx[e]] if e in idx else np.zeros(len(candidates), dtype=np.int32)
    applicable &= n('C') > 0
    dbe2 = 2+2*n('C')+n('N')-n('H')-sum(n(e) for e in ('F','Cl','Br','I'))
    return (~applicable) | ((dbe2>=0)&(dbe2%2==0))


def search_formula(p, projected, m, masses, caps, scales, h, elements, logp=None):
    # ★注目箇所｜重元素の局所候補をBeamで探索、Hは最後に逆算。
    # 共通の標準化二乗距離、または分類MLPの元素別負の対数確率を探索スコアに使用。
    # いずれも厳密な全組合せ最適化ではない。
    empty = np.empty((0, len(p)), dtype=np.int32)
    if not np.isfinite(m) or m <= 0: return empty, empty
    tol = float(tolerance(m)); order = sorted([i for i in range(len(p)) if i!=h], key=lambda i:-masses[i])
    if not order:
        n = int(np.rint(m/masses[h]))
        if 0 <= n <= caps[h] and abs(n*masses[h]-m)<=tol:
            one = np.array([[n]], dtype=np.int32); return one, one
        return empty, empty
    choices = []
    for i in order:
        # 生予測と連続質量補正の近傍を両方探索。0も候補として残す。
        a = int(np.rint(p[i])); b = int(np.rint(projected[i]))
        extra = np.argsort(-logp[i])[:5] if logp is not None else np.empty(0, dtype=np.int32)
        k = np.unique(np.clip(np.r_[0, np.arange(a-SEARCH_RADIUS,a+SEARCH_RADIUS+1), np.arange(b-SEARCH_RADIUS,b+SEARCH_RADIUS+1), extra], 0, caps[i])).astype(np.int32)
        k = k[k*masses[i]<=m+tol]; choices.append(k)
        if not len(k): return empty, empty
    rem_min = np.zeros(len(order)+1); rem_max = np.zeros(len(order)+1)
    for j in range(len(order)-1,-1,-1):
        rem_min[j]=rem_min[j+1]+choices[j][0]*masses[order[j]]
        rem_max[j]=rem_max[j+1]+choices[j][-1]*masses[order[j]]
    states=np.zeros((1,len(p)),np.int32); sm=np.zeros(1); cost=np.zeros(1)
    for j,i in enumerate(order):
        k=choices[j]; n=len(k); ns=(sm[:,None]+k*masses[i]).ravel()
        local_cost = -logp[i][k] if logp is not None else ((k-p[i])/scales[i])**2
        nc=(cost[:,None]+local_cost).ravel()
        low=np.maximum(0., (m-tol-ns-rem_max[j+1])/masses[h]); high=np.minimum(caps[h], (m+tol-ns-rem_min[j+1])/masses[h])
        ix=np.flatnonzero(low<=high)
        if not len(ix): return empty, empty
        # 残りの重元素質量の範囲からHの最小可能誤差を評価する（探索の優先順位）。
        hnear=np.clip(p[h],low[ix],high[ix])
        if logp is None: score=nc[ix]+((hnear-p[h])/scales[h])**2
        else:
            # Hは終端まで未確定。途中は近傍推定ではなく部分NLLで優先する。
            score=nc[ix]
        if j==len(order)-1:
            nh=np.rint((m-ns[ix])/masses[h]); good=(nh>=0)&(nh<=caps[h])&(np.abs(ns[ix]+nh*masses[h]-m)<=tol)
            ix=ix[good]; score=score[good]
            if not len(ix): return empty, empty
        elif len(ix)>SEARCH_BEAM:
            take=np.argpartition(score,SEARCH_BEAM-1)[:SEARCH_BEAM]; ix=ix[take]
        states=states[ix//n].copy(); states[:,i]=k[ix%n]; sm=ns[ix]; cost=nc[ix]
    nh=np.rint((m-sm)/masses[h]).astype(np.int32); states[:,h]=nh
    score=(((states-p)/scales)**2).sum(axis=1) if logp is None else -sum(logp[i][states[:,i]] for i in range(len(p)))
    order2=np.argsort(score,kind='stable')
    candidates=states[order2]; chem=candidates[dbe_valid(candidates,elements)]
    return candidates[:SEARCH_TOP], chem[:SEARCH_TOP]


# ============================================================
# 6. 評価・結果のみ保存
# ============================================================
def metrics(pred, integer, truth, unseen, mass, masses, mask=None, applied=None):
    if mask is None: mask=np.ones(len(truth),bool)
    if not mask.any(): return dict(n=0)
    p=pred[mask]; z=integer[mask]; y=truth[mask]; u=unseen[mask]; m=mass[mask]
    exists=y>0; b=z>0; tp=int((b&exists).sum()); fp=int((b&~exists).sum()); fn=int((~b&exists).sum())
    err=np.abs(p-y); int_err=np.abs(z-y); ok=np.isfinite(m)
    mass_error=np.abs(z[ok]@masses-m[ok]); mass_ok=mass_error<=tolerance(m[ok])
    return dict(n=len(y), count_mae=float(err.mean()), count_mae_present=float(err[exists].mean()) if exists.any() else None,
                integer_mae=float(int_err.mean()), integer_mae_present=float(int_err[exists].mean()) if exists.any() else None,
                count_rmse=float(np.sqrt((err**2).mean())), presence_precision=tp/max(1,tp+fp), presence_recall=tp/max(1,tp+fn),
                presence_f1=2*tp/max(1,2*tp+fp+fn), presence_exact=float(((b==exists).all(axis=1)&~u).mean()),
                formula_exact=float(((z==y).all(axis=1)&~u).mean()), mass_n=int(ok.sum()),
                mass_mae_da=float(mass_error.mean()) if ok.any() else None, mass_within_tol=float(mass_ok.mean()) if ok.any() else None,
                applied_rate=float(applied[mask].mean()) if applied is not None else None)


def evaluate(name, epoch, pred, mode, truth, unseen, mass, masses, caps, scales, h, elements, sample, summary, per_element, search_summary, logp=None):
    t0=time.monotonic(); base=rounded(pred,caps); hinv, h_ok=hydrogen_inverse(pred,mass,masses,caps,h)
    proj_int, proj_ok, projected=mass_projection(pred,mass,masses,caps,scales,h)
    methods=[('round',pred,base,None),('H_inverse',hinv,hinv,h_ok),('project_H',proj_int,proj_int,proj_ok)]
    if mode is not None:
        mode_int=rounded(mode,caps); mi, mok=hydrogen_inverse(mode_int,mass,masses,caps,h)
        methods.extend([('argmax',mode_int,mode_int,None),('argmax_H_inverse',mi,mi,mok)])
    subset=np.zeros(len(truth),bool); subset[sample]=True; eligible=np.isfinite(mass)
    groups={'all':np.ones(len(truth),bool),'mass_available':eligible,'mass_unavailable':~eligible,'search_sample':subset,'search_sample_mass':subset&eligible}
    for method, p, z, applied in methods:
        for group, mask in groups.items():
            summary.append(dict(model=name,epoch=epoch,method=method,group=group,**metrics(p,z,truth,unseen,mass,masses,mask,applied)))
        for j,e in enumerate(elements):
            y=truth[:,j]; v=z[:,j]; b=v>0; present=y>0
            tp=int((b&present).sum()); fp=int((b&~present).sum()); fn=int((~b&present).sum())
            per_element.append(dict(model=name,epoch=epoch,method=method,element=e,n=len(y),true_present=int(present.sum()),
              mae=float(np.abs(p[:,j]-y).mean()),mae_present=float(np.abs(p[present,j]-y[present]).mean()) if present.any() else None,
              integer_exact=float((v==y).mean()),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn)))
    save_csv(OUT/'summary.csv',summary); save_csv(OUT/'per_element.csv',per_element)
    # 検索サンプルでは候補がない場合のfallback込みTop1と、候補のみのRecall@Kを分ける。
    # 予測候補配列そのものは出力しない。
    keys=('mass_beam','mass_beam_DBE') + (('mass_beam_nll','mass_beam_nll_DBE') if logp is not None else ())
    results={key:dict(top1=base[sample].copy(), found=np.zeros(len(sample),bool), rank=np.zeros(len(sample),np.int32)) for key in keys}
    splits=np.cumsum(caps+1)[:-1]
    for j, i in enumerate(sample):
        c1,c2=search_formula(pred[i],projected[i],mass[i],masses,caps,scales,h,elements)
        candidates=(c1,c2)
        if logp is not None:
            c3,c4=search_formula(pred[i],projected[i],mass[i],masses,caps,scales,h,elements,np.split(logp[j],splits))
            candidates+=(c3,c4)
        for key,cand in zip(results,candidates):
            r=results[key]
            if len(cand):
                r['found'][j]=True; r['top1'][j]=cand[0]
                match=np.flatnonzero((cand==truth[i]).all(axis=1)) if not unseen[i] else []
                if len(match): r['rank'][j]=int(match[0])+1
        if (j+1)%256==0: print('SEARCH',name,epoch,j+1,'/',len(sample),flush=True)
    for key,r in results.items():
        for group, mask in [('search_sample',np.ones(len(sample),bool)),('search_sample_mass',eligible[sample])]:
            met=metrics(r['top1'],r['top1'],truth[sample],unseen[sample],mass[sample],masses,mask,r['found'])
            summary.append(dict(model=name,epoch=epoch,method=key,group=group,**met))
            ranks=r['rank'][mask]; found=r['found'][mask]; n=len(ranks)
            rec=dict(model=name,epoch=epoch,method=key,group=group,n=n,found_rate=float(found.mean()) if n else None,
                     recall1=float(((ranks>0)&(ranks<=1)).mean()) if n else None,
                     recall5=float(((ranks>0)&(ranks<=5)).mean()) if n else None,
                     recall25=float((ranks>0).mean()) if n else None,
                     mrr25=float(np.where(ranks>0,1/np.maximum(ranks,1),0).mean()) if n else None,
                     top1_with_fallback=met.get('formula_exact'),seconds=time.monotonic()-t0)
            search_summary.append(rec); print('SEARCH RESULT',rec,flush=True)
    save_csv(OUT/'summary.csv',summary); save_csv(OUT/'search_summary.csv',search_summary)
    print(pd.DataFrame([r for r in summary if r['model']==name and r['epoch']==epoch and r['group'] in ('all','search_sample_mass')])[['model','epoch','method','group','n','formula_exact','integer_mae','mass_within_tol']].to_string(index=False),flush=True)


# ============================================================
# 7. 実行：固定セル1後に実験を一括実行
# ============================================================
def main():
    start=time.monotonic(); OUT.mkdir(parents=True,exist_ok=True); seed_all(); torch.set_num_threads(CPU_THREADS)
    for package in ('rdkit','lightgbm'):
        if package=='lightgbm' and 'lightgbm' not in MODELS: continue
        if importlib.util.find_spec(package) is None: subprocess.check_call([sys.executable,'-m','pip','install','-q',package])
    from rdkit import Chem
    assert all(k in globals() for k in ('x_train','y_train','adduct_categories')), '先に固定セル1を実行'
    X=x_train; assert X.shape[1]==2003 and len(X)==len(y_train)
    codes,unique=pd.factorize(y_train.astype(str),sort=False); codes=np.asarray(codes,dtype=np.int32); unique=np.asarray(unique,dtype=str)
    train,val=next(GroupKFold(n_splits=3).split(np.arange(len(X)),groups=codes))
    assert not np.intersect1d(codes[train],codes[val]).size
    all_counts,valid,isotope=extract_counts(unique)
    original_train,original_val=len(train),len(val)
    train=train[valid[codes[train]]]; val=val[valid[codes[val]]]
    invalid_train,invalid_val=original_train-len(train),original_val-len(val)
    if TRAIN_LIMIT is not None: train=np.sort(np.random.default_rng(SEED+97).choice(train,min(TRAIN_LIMIT,len(train)),replace=False))
    if VAL_LIMIT is not None: val=np.sort(np.random.default_rng(SEED+96).choice(val,min(VAL_LIMIT,len(val)),replace=False))
    train_labels=np.unique(codes[train]); maxima=all_counts[train_labels].max(axis=0); elem=np.flatnonzero(maxima>0)
    assert 0 in elem,'Hが学習データに存在しない'; h=int(np.where(elem==0)[0][0])
    caps=maxima[elem].astype(np.int32); table=Chem.GetPeriodicTable(); elements=[table.GetElementSymbol(int(e)+1) for e in elem]
    masses=np.array([table.GetMostCommonIsotopeMass(int(e)+1) for e in elem],dtype=np.float64)
    unseen=(all_counts.sum(axis=1)!=all_counts[:,elem].sum(axis=1)); counts=all_counts[:,elem].copy(); del all_counts
    ytr=counts[codes[train]]; yva=counts[codes[val]]; uva=unseen[codes[val]]
    scales=np.maximum(1.,np.sqrt(ytr.mean(axis=0))).astype(np.float32)
    # H非出力モデルの未対応Adduct用の代替H：学習側平均のみ。
    h_fallback=float(ytr[:,h].mean()); mtr=observed_mass(X,train,adduct_categories); mva=observed_mass(X,val,adduct_categories)
    # 訓練時の質量損失だけ、同位体付き・観測質量と教師の不一致を除外。評価では除外しない。
    tr_ok=np.isfinite(mtr)&~isotope[codes[train]]&(np.abs(ytr@masses-mtr)<=tolerance(mtr))
    va_ok=np.isfinite(mva)&~isotope[codes[val]]&~uva&(np.abs(yva@masses-mva)<=tolerance(mva))
    sample=np.sort(np.random.default_rng(SEED+98).choice(len(val),min(SEARCH_SAMPLES,len(val)),replace=False))
    device=torch.device('cuda:0' if BACKEND=='auto' and torch.cuda.is_available() else BACKEND if BACKEND!='auto' else 'cpu')
    if device.type=='cuda': torch.backends.cuda.matmul.allow_tf32=True
    config=dict(models=list(MODELS),fold=1,n_folds=3,seed=SEED,outer_train=original_train,outer_val=original_val,train_rows=len(train),val_rows=len(val),
        train_labels=len(train_labels),val_labels=int(len(np.unique(codes[val]))),invalid_train=invalid_train,invalid_val=invalid_val,
        elements=elements,max_counts=caps.tolist(),monoisotopic_masses=masses.tolist(),scales=scales.tolist(),features='absolute500 + relative500 + standardized masses and missing indicators + adduct one-hot',
        mass_available_train=int(np.isfinite(mtr).sum()),mass_available_val=int(np.isfinite(mva).sum()),train_mass_consistent=int(tr_ok.sum()),val_mass_consistent_diagnostic=int(va_ok.sum()),
        val_unseen_element=int(uva.sum()),val_count_out_of_range=int((yva>caps).any(axis=1).sum()),val_isotope=int(isotope[codes[val]].sum()),
        mass_da=MASS_DA,mass_ppm=MASS_PPM,mass_lambda=MASS_LAMBDA,h_fallback=h_fallback,supported_adducts=list(SUPPORTED_ADDUCTS),
        search_samples=len(sample),search_sample_mass=int(np.isfinite(mva[sample]).sum()),search_beam=SEARCH_BEAM,search_radius=SEARCH_RADIUS,search_top=SEARCH_TOP,search_scores=['standardized_squared_distance','CE_only_negative_log_probability'],
        epochs=list(EPOCH_CHECKPOINTS),batch=BATCH,hidden=list(HIDDEN),lr=LR,ridge_alpha=RIDGE_ALPHA,lgb_rounds=LGB_ROUNDS,lgb_leaves=LGB_LEAVES,cpu_threads=CPU_THREADS,device=str(device))
    save_json(OUT/'config.json',config); print('CONFIG',config,flush=True)
    means,stds=get_base_stats(X,train); tr=make_csr(X,train,means,stds,len(adduct_categories)); va=make_csr(X,val,means,stds,len(adduct_categories))
    summary=[]; per_element=[]; search_summary=[]; curves=[]; runtime=[]
    def on_result(name,epoch,pred,mode=None,logp=None):
        evaluate(name,epoch,pred,mode,yva,uva,mva,masses,caps,scales,h,elements,sample,summary,per_element,search_summary,logp)
    for name in MODELS:
        t0=time.monotonic(); print('START',name,flush=True)
        if name=='ridge': on_result(name,0,fit_ridge(tr,va,ytr,caps))
        elif name=='lightgbm': on_result(name,0,fit_lightgbm(tr,va,ytr,caps,elements))
        elif name in ('mlp_ce','mlp_mse','mlp_mae','mlp_huber','mlp_huber_mass','mlp_huber_noH_mass'):
            train_mlp(name,tr,va,ytr,yva,mtr,mva,tr_ok,masses,caps,scales,h,device,on_result,curves,h_fallback,sample)
        else: raise ValueError(name)
        runtime.append(dict(model=name,seconds=time.monotonic()-t0)); save_csv(OUT/'runtime.csv',runtime)
        gc.collect()
    save_json(OUT/'runtime.json',dict(elapsed_seconds=time.monotonic()-start,device=str(device)))
    print('FINISHED',OUT,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=CPU_THREADS):
        main()
