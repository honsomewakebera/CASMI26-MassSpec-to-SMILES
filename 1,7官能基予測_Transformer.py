# CASMI26 セル2：官能基予測＋Transformer比較（結果のみ保存）
# 固定セル1（2003特徴版）実行後、このファイル全体をセル2に貼り付ける。
import gc, os, json, time, random, string, hashlib, shutil, importlib.util, subprocess, sys
from pathlib import Path
import numpy as np                                              # 配列・数値計算
import pandas as pd                                             # 表形式データ処理
import torch                                                    # テンソル計算・自動微分
from torch import nn                                            # ニューラルネットワークの構成要素
from torch.nn import functional as F                            # 損失関数・活性化関数など
from sklearn.model_selection import GroupKFold                  # グループ単位の交差検証

# ============================================================
# 1. 実験条件
# ============================================================
SPECTRUM = 'mz'                                            # ★変更箇所｜mz：絶対、loss：相対
SEED = 42                                                       # 乱数シード：分割・初期値・学習順を統一
EPOCHS = 1                                                      # 全学習データを1周
TRAIN_BATCH = 32                                                # 全デバイス合計のバッチサイズ
TRAIN_LIMIT = None                                              # ★変更箇所｜第1 Fold全件（None）。動作確認時のみ件数指定
VALID_SAMPLES = 1024                                            # 評価に使用する固定スペクトル数
EVAL_BATCH = 8                                                  # Teacher Forcingのバッチサイズ
N_REPEATS = 3                                                   # 各シャッフルの反復数
DMODEL, N_HEADS, D_FF = 256, 8, 512                              # 埋め込み次元・Attentionヘッド数・FFN中間次元
DROPOUT = 0.1                                                   # Dropout確率
LEARNING_RATE, WEIGHT_DECAY = 3e-4, 1e-4                         # AdamWの学習率と重み減衰
BPE_VOCAB_SIZE = 1000                                           # BPEの語彙数
MAX_SEQ_LEN_LIMIT = 512                                         # 系列長の安全上限（切り捨ては行わない）
BEAM_WIDTH, TOP_K = 40, 25                                       # Beam幅と最大候補数
LENGTH_PENALTY_ALPHA = 0.6                                      # 系列長によるスコア補正指数
RUN_BEAM = True                                                 # 各条件の学習直後にBeam評価（モデルを保存しない）
BACKEND = 'cuda'                                                # GPU必須（CPUの小規模テスト時のみ変更）
SPECIAL = ('<PAD>', '<UNK>', '<BOS>', '<EOS>')                    # 特殊トークン
CHAR_ALPHABET = tuple(sorted(set(string.printable)-set('\t\r\n\x0b\x0c ')))  # SMILESを文字単位へ戻せる初期語彙

# ★変更箇所｜官能基85種類の予測情報・正解情報を比較する。
CONDITIONS = ('A_abs', 'B_abs_group_presence', 'C_abs_group_count_mean',
              'D_abs_group_count_distribution', 'E_abs_group_presence_oracle', 'F_abs_group_count_oracle')
GROUP_EPOCHS = 10
GROUP_BATCH = 1024
GROUP_PRED_BATCH = 4096
GROUP_LR = 1e-3
HIDDEN = (512, 256)
INNER_FOLDS = 2
BEAM_SAMPLES = 1024
BUILD_BATCH = 16384
CPU_THREADS = min(4, os.cpu_count() or 1)
OUT = Path('/kaggle/working/casmi_group_prior_transformer')
START_TIME = time.monotonic()
from scipy import sparse
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score
# 分布をコンパクトに保持するための索引（mainで学習側の上限から作成）。
GROUP_CAPS = None
DIST_GROUP = None
DIST_COUNT = None
def save_json(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)

def save_csv(path, df):
    tmp = path.with_suffix(path.suffix+'.tmp')
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)

# ============================================================
# 2. BPE（前回と同じ自然BPE）
# ============================================================
class HFTokenizerAdapter:
    def __init__(self, tok):
        self.tok = tok
    def encode_batch(self, smiles):
        return [e.ids for e in self.tok.encode_batch(smiles, add_special_tokens=False)]  # SMILES文字列→ID列
    def decode(self, ids):
        return ''.join(self.tok.id_to_token(int(i)) or '' for i in ids if self.tok.id_to_token(int(i)) not in SPECIAL)  # ID列→元文字列
    def token_to_id(self, s):
        return self.tok.token_to_id(s)
    def vocab_size(self):
        return self.tok.get_vocab_size()

def build_tokenizer(fit_smiles):
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    hf = Tokenizer(BPE(unk_token='<UNK>'))                        # BPE：頻出する隣接トークンを統合
    trainer = BpeTrainer(vocab_size=BPE_VOCAB_SIZE, min_frequency=2,
                         special_tokens=list(SPECIAL), initial_alphabet=list(CHAR_ALPHABET))
    hf.train_from_iterator(fit_smiles, trainer=trainer, length=len(fit_smiles))  # ★注目箇所｜学習側の分子だけで語彙を学習
    return HFTokenizerAdapter(hf)

def build_sequences(tok, unique):
    encoded = []
    for start in range(0, len(unique), 4096):
        batch = unique[start:start+4096].tolist()
        for s, ids in zip(batch, tok.encode_batch(batch)):
            if tok.decode(ids) != s:                              # ★注目箇所｜SMILESを完全に復元できるか確認
                raise ValueError(f'Round-trip failure: {s!r}')
            encoded.append(ids)
    lengths = np.array([len(ids)+2 for ids in encoded])            # BOS・EOSを含む系列長
    max_seq = int(lengths.max())
    assert max_seq <= MAX_SEQ_LEN_LIMIT, '系列長の安全上限を超過（切り捨てなし）'
    seq = np.full((len(unique), max_seq), tok.token_to_id('<PAD>'), dtype=np.int16)  # 全分子×最大系列長
    for i, ids in enumerate(encoded):
        seq[i,:len(ids)+2] = [tok.token_to_id('<BOS>')]+ids+[tok.token_to_id('<EOS>')]
    return seq, dict(vocab=tok.vocab_size(), max_seq=max_seq, mean_len=float(lengths.mean()), molecules=len(unique))

# ============================================================
# 3. 特徴量選択・疎なピークトークン化
# ============================================================
def select_features(X, rows, n_bins):
    # ★変更箇所・★注目箇所｜2003特徴から基本3＋片方の上位Nビンだけ抽出
    # 行を先に限定して巨大な全データのコピーを避ける。
    offset = 3 if SPECTRUM == 'mz' else 1003                     # 絶対：3:1003、相対：1003:2003
    return np.concatenate([X[rows,:3], X[rows,offset:offset+n_bins]], axis=1).astype(np.float32, copy=False)  # shape=(B,3+N)

def pack_nonzero_bins(dense, width=None):
    peaks = dense[:,3:]                                          # 基本3特徴以外｜shape=(B,N)
    nonzero = np.isfinite(peaks)&(peaks>0)                        # ★注目箇所｜有効かつ正の強度のビンだけピークトークン化
    counts = nonzero.sum(axis=1, dtype=np.int32)                 # 各スペクトルの有効ピーク数
    required = max(1,int(counts.max(initial=0)))
    width = required if width is None else width
    assert width >= required, 'ピークを切り捨てない'
    ids = np.zeros((len(dense),width),dtype=np.int64)             # ビンの頻度順位ID｜shape=(B,P)
    strength = np.zeros((len(dense),width),dtype=np.float32)       # ピーク強度｜shape=(B,P)
    active = np.zeros((len(dense),width),dtype=np.bool_)           # 有効トークンmask｜True：実ピーク
    rows, cols = np.nonzero(nonzero)                             # 非ゼロ位置の行・列添字
    offsets = np.cumsum(counts,dtype=np.int64)-counts              # 各行の先頭の通し番号
    positions = np.arange(len(rows))-np.repeat(offsets,counts)    # 行内のピーク位置へ変換
    ids[rows,positions] = cols
    strength[rows,positions] = peaks[rows,cols]
    active[rows,positions] = True
    return np.ascontiguousarray(dense[:,:3]), ids, strength, active

def bucket(n, unit):
    return max(unit,((int(n)+unit-1)//unit)*unit)                  # TPU再コンパイルを抑えるため長さを一定幅で切り上げ

def tensor_pack(dense, device, width=None):
    return [torch.as_tensor(a,device=device) for a in pack_nonzero_bins(dense,width)]

# ============================================================
# 4. Transformer（Encoder 1層 / Decoder 2層、Self→Cross）
# ============================================================
class SparseSpectrumTransformer(nn.Module):
    def __init__(self, vocab, pad, n_adduct, means, stds, bins, max_seq, condition, n_elements):
        super().__init__()
        self.condition = condition
        self.pad, self.n_adduct = int(pad), int(n_adduct)
        mass_bins = np.log1p(np.clip(bins.astype(np.float32),0,None))  # ビン値を対数変換
        mass_bins = (mass_bins-mass_bins.mean())/max(float(mass_bins.std()),1e-6)  # 上位1000ビンの平均・標準偏差を全条件で共用
        self.register_buffer('bin_values',torch.tensor(mass_bins,dtype=torch.float32))
        self.register_buffer('token_types',torch.full((len(bins),),0 if SPECTRUM=='mz' else 1,dtype=torch.long))  # ★変更箇所｜片方のスペクトル種別だけを設定
        self.register_buffer('mass_mean',torch.tensor(means,dtype=torch.float32))
        self.register_buffer('mass_std',torch.tensor(stds,dtype=torch.float32))
        self.peak_projection = nn.Linear(2,DMODEL)                # ビン値・強度の2次元→256次元
        self.bin_embedding = nn.Embedding(len(bins),DMODEL)        # ★変更箇所・★注目箇所｜両条件とも1000行の表を持ち、500版では先頭500行のみ参照
        self.type_embedding = nn.Embedding(4,DMODEL)              # 絶対・相対・基本情報の種類埋め込み
        self.peak_norm = nn.LayerNorm(DMODEL)
        self.adduct_embedding = nn.Embedding(n_adduct+1,16)       # adduct ID→16次元｜未知カテゴリ用に1行追加
        self.mass_projection = nn.Sequential(nn.Linear(19,DMODEL),nn.GELU(),nn.Linear(DMODEL,DMODEL))  # 2質量＋欠損flag＋16次元→256
        enc = nn.TransformerEncoderLayer(DMODEL,N_HEADS,D_FF,DROPOUT,activation='gelu',batch_first=True,norm_first=True)
        self.encoder = nn.TransformerEncoder(enc,num_layers=1,enable_nested_tensor=False)  # Encoder Self Attention 1層
        self.encoder_norm = nn.LayerNorm(DMODEL)
        self.atom_embedding = nn.Embedding(n_elements,DMODEL)  # ★変更箇所｜官能基ID→256次元（SMILES語彙とは別）
        self.token_embedding = nn.Embedding(vocab,DMODEL,padding_idx=pad)  # SMILESトークンID→256次元
        self.position_embedding = nn.Embedding(max_seq,DMODEL)     # Decoder内の位置情報
        self.decoder_dropout = nn.Dropout(DROPOUT)
        dec = nn.TransformerDecoderLayer(DMODEL,N_HEADS,D_FF,DROPOUT,activation='gelu',batch_first=True,norm_first=True)
        self.decoder = nn.TransformerDecoder(dec,num_layers=2)     # ★注目箇所｜Self→Cross→FFNを2回
        self.decoder_norm = nn.LayerNorm(DMODEL)
        self.output_linear = nn.Linear(DMODEL,vocab)               # 256次元→語彙数のlogit
        # ★変更箇所｜Dのみ個数kの埋め込み。0個は寄与させない。
        if condition == 'D_abs_group_count_distribution':
            self.count_embedding = nn.Embedding(int(max(GROUP_CAPS))+1, DMODEL)

    def encode(self, base, ids, intensity, active, prior_ids, prior_p, prior_active):
        inp = torch.stack([self.bin_values[ids],intensity],dim=-1)  # shape=(B,P,2)｜stack：新しい次元で結合
        peaks = self.peak_norm(self.peak_projection(inp)+self.bin_embedding(ids)+self.type_embedding(self.token_types[ids]))  # ★注目箇所｜連続値＋bin ID＋種類の埋め込み｜(B,P,256)
        precursor, neutral = base[:,0],base[:,2]
        missing = (~torch.isfinite(neutral)).float().unsqueeze(1)   # 中性質量欠損フラグ｜(B,1)
        pz = torch.nan_to_num((precursor-self.mass_mean[0])/self.mass_std[0],nan=0,posinf=0,neginf=0).unsqueeze(1)
        nz = torch.nan_to_num((neutral-self.mass_mean[1])/self.mass_std[1],nan=0,posinf=0,neginf=0).unsqueeze(1)
        adduct = base[:,1]
        good = torch.isfinite(adduct)&(adduct>=0)&(adduct<self.n_adduct)
        adduct = torch.where(good,adduct,torch.full_like(adduct,self.n_adduct)).long()  # 未知IDを専用カテゴリへ
        mass_inp = torch.cat([pz,nz,missing,self.adduct_embedding(adduct)],dim=1)  # shape=(B,19)
        mass = self.mass_projection(mass_inp)+self.type_embedding.weight[2]  # 基本情報トークン｜(B,256)
        memory = torch.cat([peaks,mass.unsqueeze(1)],dim=1)         # ピーク列＋基本情報1個｜(B,P+1,256)
        padding = torch.cat([~active,torch.zeros((len(base),1),dtype=torch.bool,device=base.device)],dim=1)  # True：Attentionから除外
        # ★注目箇所｜官能基埋め込み×存在確率または期待個数。
        # 官能基はSMILESのBPEとは別語彙。種類埋め込みは両条件で共通。
        if self.condition != 'A_abs':
            if self.condition == 'D_abs_group_count_distribution':
                # ★注目箇所｜分布を個数別埋め込みへ線形結合。官能基IDと個数の情報を別々に保持。
                # p: (B,G,K), W: (K-1,D), 出力: (B,G,D)
                p = prior_p.float()
                present = p[:,:,1:].sum(-1, keepdim=True)
                prior = (self.atom_embedding(prior_ids) * present
                         + p[:,:,1:] @ self.count_embedding.weight[1:]
                         + self.type_embedding.weight[3])
            else:
                prior = self.atom_embedding(prior_ids) * prior_p.unsqueeze(-1) + self.type_embedding.weight[3]
            memory = torch.cat([memory,prior],dim=1)
            padding = torch.cat([padding,~prior_active],dim=1)
        memory = self.encoder(memory,src_key_padding_mask=padding)  # ★注目箇所｜ピーク間の関係を学習（Encoder位置埋め込みなし）
        return self.encoder_norm(memory),padding

    def decode(self, dec_ids, memory, padding):
        length = dec_ids.shape[1]
        position = torch.arange(length,device=dec_ids.device)[None,:]  # (1,T)の位置ID
        dec = self.decoder_dropout(self.token_embedding(dec_ids)+self.position_embedding(position))  # (B,T,256)
        causal = torch.ones((length,length),device=dec_ids.device,dtype=torch.bool).triu(1)  # ★注目箇所｜未来トークンを参照させない上三角mask
        decoded = self.decoder(tgt=dec,memory=memory,tgt_mask=causal,tgt_key_padding_mask=dec_ids.eq(self.pad),memory_key_padding_mask=padding)
        return self.output_linear(self.decoder_norm(decoded))    # shape=(B,T,V)

    def forward(self, base, ids, intensity, active, prior_ids, prior_p, prior_active, dec_ids):
        memory,padding = self.encode(base,ids,intensity,active,prior_ids,prior_p,prior_active)
        return self.decode(dec_ids,memory,padding)

# ============================================================
# 5. 計算デバイス・途中保存
# ============================================================
def math_sdpa(query,key,value,attn_mask=None,dropout_p=0.0,is_causal=False,*,scale=None,enable_gqa=False):
    if enable_gqa: raise ValueError('GQA unsupported')
    score = (query@key.transpose(-2,-1))*(scale if scale is not None else query.size(-1)**-0.5)  # ★注目箇所｜QK^T/√d_k
    if is_causal:
        mask = torch.ones(score.shape[-2:],device=score.device,dtype=torch.bool).tril()
        score = score.masked_fill(~mask,float('-inf'))
    if attn_mask is not None:
        score = score.masked_fill(~attn_mask,float('-inf')) if attn_mask.dtype==torch.bool else score+attn_mask
    prob = torch.nan_to_num(torch.softmax(score,dim=-1),nan=0.0)   # Attention重み（全mask時は0）
    return F.dropout(prob,p=dropout_p,training=True)@value         # 重み付きValueの和

def get_device():
    assert BACKEND in ('auto','tpu','cuda','cpu')
    if BACKEND in ('auto','tpu'):
        try:
            if importlib.util.find_spec('torch_xla') is None: raise ModuleNotFoundError('torch_xla')
            os.environ.setdefault('PJRT_DEVICE','TPU')
            import torch_xla
            import torch_xla.core.xla_model as xm
            import torch_xla.runtime as xr
            if xr.device_type() != 'TPU': raise RuntimeError('TPU is not allocated')
            device = torch_xla.device() if hasattr(torch_xla,'device') else xm.xla_device()
            mark = torch_xla.sync if hasattr(torch_xla,'sync') else xm.mark_step
            a = torch.ones((2,2),device=device); mark()
            assert float((a@a).cpu()[0,0])==2.0
            return device,mark,'tpu',1                           # 前回と同じ1デバイス（8並列は未実装）
        except Exception as exc:
            print('TPU unavailable:',repr(exc),flush=True)
            if BACKEND=='tpu': raise
    if BACKEND in ('auto','cuda'):
        if torch.cuda.is_available():
            device = torch.device('cuda:0')
            return device,lambda:None,'cuda',min(2,torch.cuda.device_count())
        if BACKEND=='cuda': raise RuntimeError('CUDA is not allocated')
    torch.set_num_threads(min(8,os.cpu_count() or 1))
    return torch.device('cpu'),lambda:None,'cpu',1

def raw_model(model):
    return model.module if isinstance(model,nn.DataParallel) else model

def seed_everything():
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

# ============================================================
# 6. 学習（Teacher Forcing）
# ============================================================
def permutation(labels,rng):
    groups={}
    for i,label in enumerate(labels): groups.setdefault(label,[]).append(i)
    keys=list(groups); rng.shuffle(keys)
    largest=max(map(len,groups.values()))
    if largest>len(labels)//2: raise RuntimeError('異なる分子への完全置換が不可能')
    order=np.array([i for k in keys for i in rng.permutation(groups[k])],dtype=np.int64)
    p=np.empty(len(labels),dtype=np.int64); p[order]=np.roll(order,largest)
    assert np.all(labels[p]!=labels)                              # ★注目箇所｜同じ分子への置換を除外
    return p

@torch.no_grad()
def beam_single(model,dense,prior,tok,max_seq,device,mark,backend):
    model=raw_model(model); model.eval()
    width=None if backend!='tpu' else bucket(max(1,int((np.isfinite(dense[:,3:])&(dense[:,3:]>0)).sum())),32)
    memory,padding=model.encode(*tensor_pack(dense,device,width),*pack_prior(prior,device,backend))
    bos,eos,pad=[tok.token_to_id(s) for s in ('<BOS>','<EOS>','<PAD>')]
    banned=[pad,tok.token_to_id('<UNK>'),bos]
    alive=np.array([[bos]],dtype=np.int64); scores=np.zeros(1,dtype=np.float32); finished=[]
    for step in range(max_seq-1):
        n,L=alive.shape
        # ★変更箇所｜TPUはbeam数・Decoder長をパディングして再コンパイル数を抑える
        b=BEAM_WIDTH if backend=='tpu' else n
        t=min(max_seq,bucket(L,8)) if backend=='tpu' else L
        a=np.full((b,t),pad,dtype=np.int64); a[:n,:L]=alive; a[n:,0]=bos
        dec=torch.as_tensor(a,device=device)
        logits=model.decode(dec,memory.expand(b,-1,-1),padding.expand(b,-1))[:,L-1,:].float()
        logits[:,banned]=-1e9
        # 前回と同じく禁止IDを除外した分布と累積log Pで候補順位を計算
        totals=F.log_softmax(logits,dim=-1)[:n]+torch.as_tensor(scores,device=device)[:,None]
        k=min(n*tok.vocab_size(),max(BEAM_WIDTH*4,BEAM_WIDTH+TOP_K))
        vals,flat=torch.topk(totals.reshape(-1),k=k,sorted=True); mark()
        vals=vals.cpu().numpy(); flat=flat.cpu().numpy(); parents=flat//tok.vocab_size(); tokens=flat%tok.vocab_size()
        live_p=[]; live_t=[]; live_s=[]; done=[]
        for p,v,s in zip(parents,tokens,vals):
            if v==eos: done.append((alive[p,1:].tolist(),float(s)))
            elif len(live_p)<BEAM_WIDTH:
                live_p.append(p); live_t.append(v); live_s.append(s)
            if len(live_p)>=BEAM_WIDTH and len(finished)+len(done)>=BEAM_WIDTH*4: break
        finished.extend(done)
        if not live_p: break
        alive=np.concatenate([alive[live_p],np.asarray(live_t,dtype=np.int64)[:,None]],axis=1); scores=np.asarray(live_s,dtype=np.float32)
    return sorted([(tok.decode(ids),s/(max(1,len(ids)+1)**LENGTH_PENALTY_ALPHA),s) for ids,s in finished],key=lambda x:x[1],reverse=True)


# ============================================================
# ★変更箇所：官能基情報のトークン化
# ============================================================
def pack_prior(prior,device,backend):
    # ★注目箇所｜D: 897クラスの連結分布を(B,G,Kmax)へ展開。半精度保存の誤差を再正規化。
    if GROUP_CAPS is not None and prior.shape[1] == len(DIST_GROUP):
        n=len(prior); g=len(GROUP_CAPS); k=int(max(GROUP_CAPS))+1
        padded=np.zeros((n,g,k),np.float32)
        padded[:,DIST_GROUP,DIST_COUNT]=prior.astype(np.float32,copy=False)
        padded/=np.maximum(padded.sum(-1,keepdims=True),1e-12)
        ids=np.broadcast_to(np.arange(g,dtype=np.int64),(n,g)).copy()
        active=padded[:,:,1:].sum(-1)>0
        return [torch.as_tensor(a,device=device) for a in (ids,padded,active)]
    # B/C/E/F: 正の値をすべて入力。閾値による切り捨てなし。
    positive=prior>0; counts=positive.sum(axis=1); width=max(1,int(counts.max(initial=0)))
    if backend=='tpu': width=bucket(width,16)
    ids=np.zeros((len(prior),width),dtype=np.int64); prob=np.zeros(ids.shape,dtype=np.float32); active=np.zeros(ids.shape,dtype=bool)
    r,c=np.nonzero(positive); pos=np.arange(len(r))-np.repeat(np.cumsum(counts)-counts,counts)
    ids[r,pos]=c; prob[r,pos]=prior[r,c]; active[r,pos]=True
    return [torch.as_tensor(x,device=device) for x in (ids,prob,active)]

def model_args(dense,prior,device,backend):
    width=None if backend!='tpu' else bucket(int((np.isfinite(dense[:,3:])&(dense[:,3:]>0)).sum(axis=1).max()),32)
    return tensor_pack(dense,device,width)+pack_prior(prior,device,backend)

def train_one(model,X,rows,seq,codes,prior,pad,device,mark,backend,d):
    opt=torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE,weight_decay=WEIGHT_DECAY); curve=[]
    for epoch in range(1,EPOCHS+1):
        model.train(); order=np.random.default_rng(SEED+epoch).permutation(len(rows)); total=0.; nt=0; start_time=time.monotonic()
        for start in range(0,len(order),TRAIN_BATCH):
            ix=order[start:start+TRAIN_BATCH]; n=len(ix)
            if backend=='tpu' and n<TRAIN_BATCH: ix=np.pad(ix,(0,TRAIN_BATCH-n),mode='edge')
            y=seq[codes[rows[ix]]].astype(np.int64); T=int((y!=pad).sum(axis=1).max())-1
            if backend=='tpu': T=min(seq.shape[1]-1,bucket(T,16))
            dec=torch.as_tensor(y[:,:T].copy(),device=device); truth=torch.as_tensor(y[:,1:T+1].copy(),device=device)
            if len(ix)>n: truth[n:]=pad
            opt.zero_grad(set_to_none=True)
            logits=model(*model_args(select_features(X,rows[ix],500),prior[ix],device,backend),dec)
            loss=F.cross_entropy(logits.flatten(0,1).float(),truth.flatten(),ignore_index=pad,reduction='sum'); count=truth.ne(pad).sum()
            (loss/count.clamp_min(1)).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); mark()
            total+=float(loss.detach().cpu()); nt+=int(count.cpu())
            if (start//TRAIN_BATCH+1)%500==0 or start+n==len(order):
                rec=dict(epoch=epoch,rows=start+n,train_ce=total/nt,n_tokens=nt,seconds=time.monotonic()-start_time); curve.append(rec); save_csv(d/'learning_curve.csv',pd.DataFrame(curve)); print(d.name,rec,flush=True)
    return total/nt

@torch.no_grad()
def eval_one(model,X,rows,seq,codes,prior,pad,device,mark,backend,condition):
    model.eval(); dense=select_features(X,rows,500); target=seq[codes[rows]].astype(np.int64)
    variants=[('normal',-1,dense,prior)]
    for r in range(N_REPEATS):
        donor=permutation(codes[rows],np.random.default_rng(SEED+1000+r))
        for name,sl in [('base_shuffle',slice(0,3)),('fragment_shuffle',slice(3,None)),('spectrum_shuffle',slice(None))]:
            arr=dense.copy(); arr[:,sl]=dense[donor,sl]; variants.append((name,r,arr,prior))
        if condition!='A_abs': variants.append(('group_shuffle',r,dense,prior[donor]))
    records=[]
    for name,r,arr,pr in variants:
        sums=np.zeros(3,dtype=np.float64); nt=0
        for start in range(0,len(rows),EVAL_BATCH):
            ix=np.arange(start,min(start+EVAL_BATCH,len(rows))); n=len(ix)
            if backend=='tpu' and n<EVAL_BATCH: ix=np.pad(ix,(0,EVAL_BATCH-n),mode='edge')
            y=target[ix]; T=int((y!=pad).sum(axis=1).max())-1
            if backend=='tpu': T=min(seq.shape[1]-1,bucket(T,16))
            dec=torch.as_tensor(y[:,:T].copy(),device=device); truth=torch.as_tensor(y[:,1:T+1].copy(),device=device)
            lp=F.log_softmax(model(*model_args(arr[ix],pr[ix],device,backend),dec).float(),dim=-1)
            correct=lp.gather(-1,truth.unsqueeze(-1)).squeeze(-1); mask=truth.ne(pad); mask[n:]=False
            vals=torch.stack([(-correct*mask).sum(),((lp.argmax(-1)==truth)&mask).sum(),(correct.exp()*mask).sum(),mask.sum()]); mark(); vals=vals.cpu().numpy()
            sums+=vals[:3]; nt+=int(vals[3])
        records.append(dict(condition=condition,shuffle=name,repeat=r,ce=sums[0]/nt,token_accuracy=sums[1]/nt,mean_true_prob=sums[2]/nt,n_tokens=nt))
    df=pd.DataFrame(records); df['delta_ce']=df.ce-df.ce.iloc[0]; return df

def eval_beam(model,X,rows,prior,unique,codes,tok,max_seq,device,mark,backend,d):
    from rdkit import Chem,RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog('rdApp.error')
    def info(s):
        try:
            m=Chem.MolFromSmiles(str(s)); return (Chem.MolToSmiles(m,isomericSmiles=True),rdMolDescriptors.CalcMolFormula(m)) if m is not None else (None,None)
        except Exception: return None,None
    from rdkit.Chem import Fragments
    defs=[f for name,f in sorted(vars(Fragments).items()) if name.startswith('fr_') and callable(f)]
    def group_info(s):
        try:
            m=Chem.MolFromSmiles(str(s)); return tuple(f(m) for f in defs) if m is not None else None
        except Exception: return None
    out=[]
    for i,row in enumerate(rows):
        raw=beam_single(model,select_features(X,np.array([row]),500),prior[i:i+1],tok,max_seq,device,mark,backend)
        ranked=[]; seen=set()
        for text,_,_ in raw:
            c,f=info(text)
            if c is None or c in seen: continue
            ranked.append((c,f)); seen.add(c)
            if len(ranked)>=TOP_K: break
        truth,formula=info(unique[codes[row]]); rank=next((j+1 for j,(c,f) in enumerate(ranked) if truth is not None and c==truth),0)
        out.append(dict(row_id=int(row),rank=rank,mrr25=1/rank if rank else 0.,recall25=int(rank>0),top1_exact=int(rank==1),formula_top1=int(bool(ranked) and formula is not None and ranked[0][1]==formula),formula_at25=int(formula is not None and any(f==formula for _,f in ranked)),valid_unique=len(ranked),n_completed=len(raw)))
        # ★変更箇所｜生成候補の官能基個数・存在の完全一致も測る（85定義全体）。
        target_group=group_info(unique[codes[row]])
        pred_group=[group_info(c) for c,_ in ranked]
        target_presence=tuple(x>0 for x in target_group) if target_group is not None else None
        pred_presence=[tuple(x>0 for x in g) if g is not None else None for g in pred_group]
        out[-1].update(group_count_top1=int(bool(pred_group) and target_group is not None and pred_group[0]==target_group),
                       group_count_at25=int(target_group is not None and target_group in pred_group),
                       group_presence_top1=int(bool(pred_presence) and target_presence is not None and pred_presence[0]==target_presence),
                       group_presence_at25=int(target_presence is not None and target_presence in pred_presence))
        if (i+1)%16==0 or i+1==len(rows): save_csv(d/'beam_per_spectrum.csv',pd.DataFrame(out)); print('BEAM',d.name,i+1,'/',len(rows),flush=True)
    df=pd.DataFrame(out); result=df.drop(columns=['row_id','rank']).mean().to_dict(); result['n']=len(df); save_csv(d/'beam_results.csv',pd.DataFrame([result])); return result


# 7. 質量標準化（Transformer用）
def mass_stats(X, rows):
    means=[]; stds=[]
    for col in (0,2):
        a=np.asarray(X[rows,col],dtype=np.float32); a=a[np.isfinite(a)]
        means.append(float(a.mean()) if len(a) else 0.)
        stds.append(max(float(a.std()),1e-6) if len(a) else 1.)
    return means,stds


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
        # ★変更箇所｜分類ヘッドの並びを元の官能基順へ戻すためのflat索引。
        starts=np.r_[0,np.cumsum(caps+1)]
        grouped=np.concatenate([np.arange(starts[j],starts[j+1]) for j in order])
        self.flat_inverse=np.argsort(grouped).tolist()

    def distribution(self,z):
        blocks=[z[:,a:b].reshape(len(z),d-c,w).float().softmax(-1).flatten(1)
                for a,b,c,d,w in self.blocks]
        return torch.cat(blocks,1)[:,self.flat_inverse]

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


def group_dense(X, rows, means, stds, n_adduct):
    # 前回CSRと同一の特徴順｜標準化質量2、欠損2、Adduct one-hot、絶対500、相対500。
    raw=np.concatenate([X[rows,:503],X[rows,1003:1503]],axis=1).astype(np.float32,copy=False)
    m=raw[:,[0,2]]; ok=np.isfinite(m)
    z=np.nan_to_num((m-means)/stds,nan=0.,posinf=0.,neginf=0.)
    ad=raw[:,1]; good=np.isfinite(ad)&(ad>=0)&(ad<n_adduct)
    ad=np.where(good,ad,n_adduct).astype(np.int32)
    one=np.zeros((len(rows),n_adduct+1),np.float32); one[np.arange(len(rows)),ad]=1.
    return np.column_stack([z,(~ok).astype(np.float32),one,np.nan_to_num(raw[:,3:],nan=0.,posinf=0.,neginf=0.)]).astype(np.float32,copy=False)



# ============================================================
# 8. 官能基分類モデルのOOF学習・予測
# ============================================================
def fit_group(X, rows, codes, labels, caps, name, device, inner, curve):
    seed_everything(); means,stds=get_base_stats(X,rows)
    data=make_csr(X,rows,means,stds,len(adduct_categories))
    model=GroupMLP(data.shape[1],caps,[],name).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=GROUP_LR,weight_decay=WEIGHT_DECAY)
    for epoch in range(1,GROUP_EPOCHS+1):
        model.train(); start=time.monotonic(); order=np.random.default_rng(SEED+epoch).permutation(len(rows))
        total=torch.zeros((),device=device)
        for sl in batches(len(order),GROUP_BATCH):
            ix=order[sl]; x=torch.as_tensor(data[ix].toarray(),device=device)
            y=torch.as_tensor(labels[codes[rows[ix]]],device=device)
            opt.zero_grad(set_to_none=True); z,_=model(x)
            # ★注目箇所｜BCEは存在の多ラベル分類、CEは官能基ごとの個数分布。
            loss=F.binary_cross_entropy_with_logits(z,(y>0).float()) if model.is_binary else model.group.loss(z,y)
            loss.backward(); opt.step(); total+=loss.detach()*len(ix)
        rec=dict(model=name,inner=inner,epoch=epoch,loss=float(total.cpu())/len(rows),seconds=time.monotonic()-start)
        curve.append(rec); save_csv(OUT/'group_learning_curve.csv',pd.DataFrame(curve)); print('GROUP TRAIN',rec,flush=True)
    del data,opt; gc.collect(); return model,means,stds

@torch.no_grad()
def predict_group(model,X,rows,means,stds,device):
    model.eval()
    x=torch.as_tensor(group_dense(X,rows,means,stds,len(adduct_categories)),device=device)
    z,_=model(x)
    if model.is_binary: return z.float().sigmoid().cpu().numpy(),None
    mean,_,_=model.group.decode(z)
    return mean.cpu().numpy(),model.group.distribution(z).cpu().numpy()


def prior_metrics(name,prior,truth,distribution=None):
    # ★変更箇所｜共通1024検証行で予測器を診断。全検証行の前回結果とは別集計。
    if name=='B_abs_group_presence': score=prior
    elif distribution is not None:
        starts=np.r_[0,np.cumsum(GROUP_CAPS+1)]
        score=1-distribution[:,starts[:-1]]
    else: score=np.clip(prior,0,1)
    y=truth>0; pred=score>=.5; tp=(pred&y).sum(0); fp=(pred&~y).sum(0); fn=(~pred&y).sum(0)
    div=lambda a,b: np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
    ap=[average_precision_score(y[:,j],score[:,j]) for j in range(y.shape[1]) if y[:,j].any() and not y[:,j].all()]
    out=dict(model=name,n=len(y),macro_f1=float(div(2*tp,2*tp+fp+fn).mean()),micro_f1=float(2*tp.sum()/max(1,2*tp.sum()+fp.sum()+fn.sum())),presence_exact=float((pred==y).all(1).mean()),macro_ap=float(np.mean(ap)) if ap else None,ap_groups=len(ap))
    if distribution is not None:
        out.update(count_mae=float(np.abs(prior-truth).mean()),count_mae_present=float(np.abs(prior-truth)[y].mean()) if y.any() else None,
                   count_rounded_exact=float((np.rint(prior)==truth).all(1).mean()))
    return out


def main():
    global GROUP_CAPS,DIST_GROUP,DIST_COUNT
    assert all(k in globals() for k in ('x_train','y_train','top_mz1000','adduct_categories')), '先に固定セル1を実行'
    assert x_train.shape[1]==2003 and len(x_train)==len(y_train)
    OUT.mkdir(parents=True,exist_ok=True)
    device,mark,backend,n_devices=get_device(); torch.backends.mha.set_fastpath_enabled(False); torch.set_num_threads(CPU_THREADS)
    # GPUを確保してからパッケージ・教師データの準備へ進む。
    for package in ('tokenizers','rdkit'):
        if importlib.util.find_spec(package) is None: subprocess.check_call([sys.executable,'-m','pip','install','-q',package])
    from rdkit import rdBase
    X=x_train; codes,unique=pd.factorize(y_train.astype(str),sort=False); codes=np.asarray(codes,np.int32); unique=np.asarray(unique,dtype=str)
    fold_train,fold_val=next(GroupKFold(n_splits=3).split(np.arange(len(X)),groups=codes))
    assert not np.intersect1d(codes[fold_train],codes[fold_val]).size
    groups,atoms,valid,names,descs=extract_labels(unique); del atoms
    train_all=fold_train[valid[codes[fold_train]]]; val_all=fold_val[valid[codes[fold_val]]]
    train_rows=train_all if TRAIN_LIMIT is None else np.sort(np.random.default_rng(SEED+97).choice(train_all,min(TRAIN_LIMIT,len(train_all)),replace=False))
    rows=np.sort(np.random.default_rng(SEED+98).choice(val_all,min(VALID_SAMPLES,len(val_all)),replace=False))
    fit_labels=np.unique(codes[train_rows]); caps_all=groups[fit_labels].max(0); active=np.flatnonzero(caps_all>0)
    assert len(active)>0
    labels=groups[:,active].copy(); del groups
    GROUP_CAPS=caps_all[active].astype(np.int32); g=len(active); widths=GROUP_CAPS+1; w=int(widths.sum())
    DIST_GROUP=np.repeat(np.arange(g),widths); DIST_COUNT=np.concatenate([np.arange(k) for k in widths])
    tok=build_tokenizer(unique[fit_labels].tolist()); seq,stats=build_sequences(tok,np.where(valid,unique,'')); vocab=tok.vocab_size(); pad=tok.token_to_id('<PAD>')
    save_csv(OUT/'group_definitions.csv',pd.DataFrame(dict(group_index=active,group=[names[j] for j in active],description=[descs[j] for j in active],cap=GROUP_CAPS)))
    config=dict(conditions=list(CONDITIONS),fold=1,seed=SEED,outer_train_rows=len(fold_train),outer_val_rows=len(fold_val),train_rows=len(train_rows),valid_rows=len(rows),train_labels=len(fit_labels),invalid_train=len(fold_train)-len(train_all),invalid_val=len(fold_val)-len(val_all),rdkit_version=rdBase.rdkitVersion,groups=[names[j] for j in active],group_caps=GROUP_CAPS.tolist(),distribution_width=w,group_models=['mlp_bce','mlp_ce'],group_epochs=GROUP_EPOCHS,group_batch=GROUP_BATCH,group_hidden=list(HIDDEN),group_lr=GROUP_LR,inner_folds=INNER_FOLDS,group_features='absolute500 + relative500 + standardized masses and missing flags + adduct one-hot',validation_predictor='mean probabilities of inner models',distribution_storage='float16 RAM, re-normalized during input',bins=500,epochs=EPOCHS,batch=TRAIN_BATCH,d_model=DMODEL,heads=N_HEADS,ffn=D_FF,dropout=DROPOUT,lr=LEARNING_RATE,tokenizer=stats,beam_width=BEAM_WIDTH,top_k=TOP_K,beam_samples=min(BEAM_SAMPLES,len(rows)),length_penalty=LENGTH_PENALTY_ALPHA,backend=backend)
    save_json(OUT/'config.json',config); print('CONFIG',config,flush=True)
    t0=time.monotonic(); curve=[]; tr_prior={}; va_prior={}
    need_b='B_abs_group_presence' in CONDITIONS; need_c=any(k in CONDITIONS for k in ('C_abs_group_count_mean','D_abs_group_count_distribution'))
    need_dist='D_abs_group_count_distribution' in CONDITIONS
    # ★変更箇所｜必要な予測器だけ学習。全分布はfloat16でRAMに保持し、ファイルへは保存しない。
    truth=labels[codes[rows]]; metrics=[]
    for name,needed in [('mlp_bce',need_b),('mlp_ce',need_c)]:
        if not needed: continue
        key='B_abs_group_presence' if name=='mlp_bce' else 'C_abs_group_count_mean'
        tr_prior[key]=np.empty((len(train_rows),g),np.float32); va_prior[key]=np.zeros((len(rows),g),np.float32)
        dk='D_abs_group_count_distribution'
        if name=='mlp_ce' and need_dist: tr_prior[dk]=np.empty((len(train_rows),w),np.float16)
        val_dist=np.zeros((len(rows),w),np.float32) if name=='mlp_ce' else None
        seen=np.zeros(len(train_rows),bool)
        for inner,(fit,hold) in enumerate(GroupKFold(n_splits=INNER_FOLDS).split(train_rows,groups=codes[train_rows]),1):
            assert not np.intersect1d(codes[train_rows[fit]],codes[train_rows[hold]]).size
            print('GROUP INNER',name,inner,'fit',len(fit),'hold',len(hold),flush=True)
            model,means,stds=fit_group(X,train_rows[fit],codes,labels,GROUP_CAPS,name,device,inner,curve)
            for sl in batches(len(rows),GROUP_PRED_BATCH):
                a,b=predict_group(model,X,rows[sl],means,stds,device); va_prior[key][sl]+=a/INNER_FOLDS
                if val_dist is not None: val_dist[sl]+=b/INNER_FOLDS
            for sl in batches(len(hold),GROUP_PRED_BATCH):
                ix=hold[sl]; a,b=predict_group(model,X,train_rows[ix],means,stds,device); tr_prior[key][ix]=a
                if name=='mlp_ce' and need_dist: tr_prior[dk][ix]=b
                seen[ix]=True
                if sl.stop==len(hold) or sl.start//GROUP_PRED_BATCH%40==0: print('OOF',name,inner,sl.stop,'/',len(hold),flush=True)
            del model; gc.collect()
            if backend=='cuda': torch.cuda.empty_cache()
        assert seen.all()
        metrics.append(prior_metrics(key,va_prior[key],truth,val_dist))
        if name=='mlp_ce' and need_dist: va_prior[dk]=val_dist.astype(np.float16)
        del val_dist
    save_csv(OUT/'group_prior_metrics.csv',pd.DataFrame(metrics)); print('GROUP PRIOR',pd.DataFrame(metrics).to_string(index=False),flush=True)
    prior_seconds=time.monotonic()-t0
    means,stds=mass_stats(X,train_rows); bins=np.asarray(top_mz1000,np.int32)
    summary=[]; shuffle=[]; beam_ix=np.sort(np.random.default_rng(SEED+99).choice(len(rows),min(BEAM_SAMPLES,len(rows)),replace=False))
    for condition in CONDITIONS:
        d=OUT/condition; d.mkdir(exist_ok=True); seed_everything()
        model=SparseSpectrumTransformer(vocab,pad,len(adduct_categories),means,stds,bins,seq.shape[1],condition,g).to(device)
        if backend=='cuda' and n_devices>1: model=nn.DataParallel(model,device_ids=list(range(n_devices)))
        if condition=='A_abs': tr=np.zeros((len(train_rows),1),np.float32); va=np.zeros((len(rows),1),np.float32)
        elif condition=='E_abs_group_presence_oracle': tr=(labels[codes[train_rows]]>0).astype(np.float32); va=(truth>0).astype(np.float32)
        elif condition=='F_abs_group_count_oracle': tr=labels[codes[train_rows]].astype(np.float32); va=truth.astype(np.float32)
        else: tr=tr_prior.pop(condition); va=va_prior.pop(condition)
        start=time.monotonic()
        train_ce=train_one(model,X,train_rows,seq,codes,tr,pad,device,mark,backend,d)
        df=eval_one(model,X,rows,seq,codes,va,pad,device,mark,backend,condition); save_csv(d/'shuffle_results.csv',df); shuffle.append(df); save_csv(OUT/'shuffle_summary.csv',pd.concat(shuffle,ignore_index=True))
        base=df.iloc[0]; rec=dict(condition=condition,train_ce=train_ce,val_ce=base.ce,token_accuracy=base.token_accuracy,mean_true_prob=base.mean_true_prob)
        summary.append(rec); save_csv(OUT/'summary.csv',pd.DataFrame(summary)); print(rec,flush=True)
        if RUN_BEAM: rec.update(eval_beam(model,X,rows[beam_ix],va[beam_ix],unique,codes,tok,seq.shape[1],device,mark,backend,d))
        rec['seconds']=time.monotonic()-start; save_csv(OUT/'summary.csv',pd.DataFrame(summary)); print('CONDITION COMPLETE',rec,flush=True)
        del model,tr,va; gc.collect(); mark()
        if backend=='cuda': torch.cuda.empty_cache()
    save_json(OUT/'runtime.json',dict(backend=backend,devices_used=n_devices,prior_seconds=prior_seconds,elapsed_seconds=time.monotonic()-START_TIME)); print(pd.DataFrame(summary).to_string(index=False),flush=True); print('FINISHED',OUT,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=CPU_THREADS): main()
