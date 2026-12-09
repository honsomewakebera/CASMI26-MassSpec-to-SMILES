# CASMI26 セル2：原子種類／原子数予測入力Transformer比較（結果のみ保存）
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
BACKEND = 'auto'                                                # TPU → GPU → CPU（割り当て済み環境のみ）
SPECIAL = ('<PAD>', '<UNK>', '<BOS>', '<EOS>')                    # 特殊トークン
CHAR_ALPHABET = tuple(sorted(set(string.printable)-set('\t\r\n\x0b\x0c ')))  # SMILESを文字単位へ戻せる初期語彙

# ★変更箇所｜原子情報の比較5条件（共通の原子数予測器を使用）
CONDITIONS = ('A_abs', 'B_abs_type_pred', 'C_abs_count_pred', 'D_abs_type_oracle', 'E_abs_count_oracle')
ATOM_EPOCHS = 5          # 原子数予測MLPの学習周回数
ATOM_BATCH = 1024        # 原子数予測MLPのバッチサイズ
ATOM_LR = 1e-3           # AdamW学習率
ATOM_HIDDEN = (512, 256) # 共通隠れ層
INNER_FOLDS = 2          # 分子単位OOF予測｜学習対象自身の教師を見せない
BEAM_SAMPLES = 1024
TYPE_THRESHOLD = 0.5     # 元素存在の評価だけに使用（Encoderは連続値）
OUT = Path('/kaggle/working/casmi_atom_prior_experiment')
START_TIME = time.monotonic()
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
        self.atom_embedding = nn.Embedding(n_elements,DMODEL)  # ★変更箇所｜元素ID→256次元（SMILES語彙とは別）
        self.token_embedding = nn.Embedding(vocab,DMODEL,padding_idx=pad)  # SMILESトークンID→256次元
        self.position_embedding = nn.Embedding(max_seq,DMODEL)     # Decoder内の位置情報
        self.decoder_dropout = nn.Dropout(DROPOUT)
        dec = nn.TransformerDecoderLayer(DMODEL,N_HEADS,D_FF,DROPOUT,activation='gelu',batch_first=True,norm_first=True)
        self.decoder = nn.TransformerDecoder(dec,num_layers=2)     # ★注目箇所｜Self→Cross→FFNを2回
        self.decoder_norm = nn.LayerNorm(DMODEL)
        self.output_linear = nn.Linear(DMODEL,vocab)               # 256次元→語彙数のlogit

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
        # ★注目箇所｜元素埋め込み×存在確率または期待原子数。
        # 元素はSMILESのBPEとは別語彙。種類埋め込みは両条件で共通。
        if self.condition != 'A_abs':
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
# ★変更箇所：原子数の多ヘッド分類と分子単位OOF予測
# ============================================================
def extract_atom_counts(unique):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.error')
    # 元素番号1～118を一旦保持。Hは暗黙・明示水素を合算する。
    counts=np.zeros((len(unique),118),dtype=np.int16)
    valid=np.ones(len(unique),dtype=bool)
    for j,text in enumerate(unique):
        try:
            mol=Chem.MolFromSmiles(str(text))
            if mol is None: raise ValueError('invalid SMILES')
            for atom in mol.GetAtoms():
                z=atom.GetAtomicNum()
                if not 1<=z<=118: raise ValueError('unsupported atomic number')
                counts[j,z-1]+=1
                if z!=1: counts[j,0]+=atom.GetTotalNumHs(includeNeighbors=False)
        except Exception:
            counts[j]=0; valid[j]=False
        if (j+1)%50000==0: print('ATOM LABELS',j+1,'/',len(unique),flush=True)
    return counts,valid


def mass_stats(X, rows):
    means=[]; stds=[]
    for col in (0,2):
        a=np.asarray(X[rows,col],dtype=np.float32); a=a[np.isfinite(a)]
        means.append(float(a.mean()) if len(a) else 0.)
        stds.append(max(float(a.std()),1e-6) if len(a) else 1.)
    return means,stds


def atom_features(X,rows,device):
    # 元の1003特徴だけ使用。行単位で読み、全dense行列は作らない。
    a=np.concatenate([X[rows,:503],X[rows,1003:1503]],axis=1).astype(np.float32,copy=False)
    return torch.as_tensor(a,device=device)


class AtomPredictor(nn.Module):
    def __init__(self, max_counts, n_adduct, means,stds):
        super().__init__()
        self.n_adduct=int(n_adduct)
        self.register_buffer('mass_mean',torch.tensor(means,dtype=torch.float32))
        self.register_buffer('mass_std',torch.tensor(stds,dtype=torch.float32))
        self.adduct=nn.Embedding(n_adduct+1,16)
        # 基本3特徴のうちadductを16次元に展開、質量の欠損フラグ2個を追加。
        self.body=nn.Sequential(nn.Linear(1020,ATOM_HIDDEN[0]),nn.GELU(),nn.LayerNorm(ATOM_HIDDEN[0]),
                                nn.Linear(ATOM_HIDDEN[0],ATOM_HIDDEN[1]),nn.GELU(),nn.LayerNorm(ATOM_HIDDEN[1]))
        self.widths=[int(k)+1 for k in max_counts]
        # 各元素に独立の0～最大原子数の分類ヘッド。まとめて線形演算し、後で分割。
        self.head=nn.Linear(ATOM_HIDDEN[1],sum(self.widths))
    def forward(self,x):
        m=x[:,[0,2]]; ok=torch.isfinite(m)
        m=torch.nan_to_num((m-self.mass_mean)/self.mass_std,nan=0.,posinf=0.,neginf=0.)
        a=x[:,1]; good=torch.isfinite(a)&(a>=0)&(a<self.n_adduct)
        a=torch.where(good,a,torch.full_like(a,self.n_adduct)).long()
        peaks=torch.nan_to_num(x[:,3:],nan=0.,posinf=0.,neginf=0.)
        h=self.body(torch.cat([m,(~ok).float(),self.adduct(a),peaks],dim=1))
        return self.head(h)


def atom_loss(logits, y, widths):
    # ★注目箇所｜元素ごとのCEを同じ重みで平均。分布から種類と個数を共通予測。
    return torch.stack([F.cross_entropy(h.float(),y[:,i],reduction='none')
                        for i,h in enumerate(logits.split(widths,dim=1))],dim=1).mean(dim=1)


@torch.no_grad()
def predict_atoms(model,X,rows,device,mark,backend):
    model.eval(); widths=raw_model(model).widths
    # 0回の確率、期待値、最頻値のみ保持（全分布は保存不要）。
    out=np.empty((len(rows),len(widths),3),dtype=np.float32)
    for start in range(0,len(rows),ATOM_BATCH):
        rr=rows[start:start+ATOM_BATCH]; n=len(rr)
        if backend=='tpu' and n<ATOM_BATCH: rr=np.pad(rr,(0,ATOM_BATCH-n),mode='edge')
        logits=model(atom_features(X,rr,device)); parts=[]
        for h in logits.split(widths,dim=1):
            p=h.float().softmax(dim=1); k=torch.arange(h.shape[1],device=device,dtype=p.dtype)
            parts.append(torch.stack([1-p[:,0],(p*k).sum(dim=1),p.argmax(dim=1).float()],dim=1))
        v=torch.stack(parts,dim=1); mark(); out[start:start+n]=v[:n].cpu().numpy()
    return out


def fit_atom_predictor(X,rows,codes,counts,max_counts,device,mark,backend,n_devices,inner,curve):
    seed_everything(); means,stds=mass_stats(X,rows)
    model=AtomPredictor(max_counts,len(adduct_categories),means,stds).to(device)
    widths=model.widths
    if backend=='cuda' and n_devices>1: model=nn.DataParallel(model,device_ids=list(range(n_devices)))
    opt=torch.optim.AdamW(model.parameters(),lr=ATOM_LR,weight_decay=WEIGHT_DECAY)
    for epoch in range(1,ATOM_EPOCHS+1):
        model.train(); rng=np.random.default_rng(SEED+inner*100+epoch)
        order=rng.permutation(len(rows)); total=0.; done=0; t0=time.monotonic()
        for start in range(0,len(order),ATOM_BATCH):
            rr=rows[order[start:start+ATOM_BATCH]]; n=len(rr)
            if backend=='tpu' and n<ATOM_BATCH: rr=np.pad(rr,(0,ATOM_BATCH-n),mode='edge')
            y=torch.as_tensor(counts[codes[rr]].astype(np.int64),device=device)
            opt.zero_grad(set_to_none=True); losses=atom_loss(model(atom_features(X,rr,device)),y,widths)
            loss=losses[:n].mean(); loss.backward(); opt.step(); mark()
            total+=float(loss.detach().cpu())*n; done+=n
            if (start//ATOM_BATCH+1)%200==0 or done==len(rows):
                rec=dict(inner_fold=inner,epoch=epoch,rows=done,ce=total/done,seconds=time.monotonic()-t0)
                curve.append(rec); save_csv(OUT/'atom_learning_curve.csv',pd.DataFrame(curve)); print('ATOM MLP',rec,flush=True)
    return model


def atom_metrics(pred,truth,unseen,mode=None):
    p=pred[:,:,0]; expected=pred[:,:,1]; mode=pred[:,:,2].astype(np.int32) if mode is None else mode
    y=truth>0; b=p>=TYPE_THRESHOLD; rounded=np.rint(expected).astype(np.int32)
    tp=(b&y).sum(); fp=(b&~y).sum(); fn=(~b&y).sum()
    return dict(n=len(truth),presence_precision=float(tp/max(1,tp+fp)),presence_recall=float(tp/max(1,tp+fn)),
                presence_f1=float(2*tp/max(1,2*tp+fp+fn)),presence_exact=float(((b==y).all(axis=1)&~unseen).mean()),
                count_mae=float(np.abs(expected-truth).mean()),count_mae_present=float(np.abs(expected-truth)[y].mean()),
                formula_exact_mode=float(((mode==truth).all(axis=1)&~unseen).mean()),
                formula_exact_rounded=float(((rounded==truth).all(axis=1)&~unseen).mean()),unseen_element_rate=float(unseen.mean()))


def pack_prior(prior,device,backend):
    # ★注目箇所｜元素の正の存在確率／期待原子数を全て入力。閾値なし。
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
        if condition!='A_abs': variants.append(('atom_shuffle',r,dense,prior[donor]))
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
        if (i+1)%16==0 or i+1==len(rows): save_csv(d/'beam_per_spectrum.csv',pd.DataFrame(out)); print('BEAM',d.name,i+1,'/',len(rows),flush=True)
    df=pd.DataFrame(out); result=df.drop(columns=['row_id','rank']).mean().to_dict(); result['n']=len(df); save_csv(d/'beam_results.csv',pd.DataFrame([result])); return result

def main():
    assert all(k in globals() for k in ('x_train','y_train','top_mz1000','top_loss1000','adduct_categories')), '先に固定セル1を実行'
    assert x_train.shape[1]==2003 and len(x_train)==len(y_train)
    for package in ('tokenizers','rdkit'):
        if importlib.util.find_spec(package) is None: subprocess.check_call([sys.executable,'-m','pip','install','-q',package])
    from rdkit import Chem
    OUT.mkdir(parents=True,exist_ok=True)
    X=x_train; codes,unique=pd.factorize(y_train.astype(str),sort=False); codes=np.asarray(codes,dtype=np.int32); unique=np.asarray(unique,dtype=str)
    fold_train,fold_val=next(GroupKFold(n_splits=3).split(np.arange(len(X)),groups=codes))
    assert not np.intersect1d(codes[fold_train],codes[fold_val]).size
    all_counts,valid=extract_atom_counts(unique)
    # 解析不能なSMILESは比較全条件から同じように除外し、件数を報告する。
    train_all=fold_train[valid[codes[fold_train]]]; val_all=fold_val[valid[codes[fold_val]]]
    train_rows=train_all if TRAIN_LIMIT is None else np.sort(np.random.default_rng(SEED+97).choice(train_all,min(TRAIN_LIMIT,len(train_all)),replace=False))
    rows=np.sort(np.random.default_rng(SEED+98).choice(val_all,min(VALID_SAMPLES,len(val_all)),replace=False))
    fit_labels=np.unique(codes[train_rows]); elem=np.flatnonzero(all_counts[fit_labels].max(axis=0)>0)
    counts=all_counts[:,elem].copy(); max_counts=counts[fit_labels].max(axis=0)
    unseen=(all_counts.sum(axis=1)!=counts.sum(axis=1)); del all_counts
    elements=[Chem.GetPeriodicTable().GetElementSymbol(int(z)+1) for z in elem]
    print('ELEMENTS',dict(zip(elements,max_counts.tolist())),flush=True)
    tok=build_tokenizer(unique[np.unique(codes[train_all])].tolist()); seq,stats=build_sequences(tok,np.where(valid,unique,'')); vocab=tok.vocab_size(); pad=tok.token_to_id('<PAD>')
    device,mark,backend,n_devices=get_device(); print('DEVICE',device,backend,n_devices,flush=True); torch.backends.mha.set_fastpath_enabled(False)
    if backend=='tpu': F.scaled_dot_product_attention=math_sdpa
    config=dict(conditions=list(CONDITIONS),seed=SEED,fold=1,outer_train_rows=len(fold_train),outer_val_rows=len(fold_val),train_rows=len(train_rows),valid_rows=len(rows),train_labels=len(fit_labels),outer_invalid_train_rows=len(fold_train)-len(train_all),outer_invalid_val_rows=len(fold_val)-len(val_all),invalid_unique=int((~valid).sum()),elements=elements,max_counts=max_counts.tolist(),atom_epochs=ATOM_EPOCHS,atom_batch=ATOM_BATCH,atom_hidden=list(ATOM_HIDDEN),atom_lr=ATOM_LR,inner_folds=INNER_FOLDS,atom_predictor_validation='ensemble of inner models (mean presence, mean expected count; exact formula uses rounded expected count)',bins=500,epochs=EPOCHS,batch=TRAIN_BATCH,d_model=DMODEL,heads=N_HEADS,ffn=D_FF,dropout=DROPOUT,lr=LEARNING_RATE,weight_decay=WEIGHT_DECAY,tokenizer=stats,beam_width=BEAM_WIDTH,top_k=TOP_K,beam_samples=min(BEAM_SAMPLES,len(rows)),length_penalty=LENGTH_PENALTY_ALPHA)
    save_json(OUT/'config.json',config)
    # ★注目箇所｜外側第1 Foldの学習データをさらに分子単位で分割。
    # 各Transformer学習行の補助予測は、その分子を見ていないMLPから取得。
    t0=time.monotonic(); train_pred=np.empty((len(train_rows),len(elem),3),dtype=np.float32)
    va_sum=np.zeros((len(rows),len(elem),3),dtype=np.float32); curve=[]; seen=np.zeros(len(train_rows),dtype=bool)
    for inner,(fit,hold) in enumerate(GroupKFold(n_splits=INNER_FOLDS).split(train_rows,groups=codes[train_rows]),1):
        assert not np.intersect1d(codes[train_rows[fit]],codes[train_rows[hold]]).size
        print('ATOM INNER',inner,'fit',len(fit),'hold',len(hold),flush=True)
        model=fit_atom_predictor(X,train_rows[fit],codes,counts,max_counts,device,mark,backend,n_devices,inner,curve)
        train_pred[hold]=predict_atoms(model,X,train_rows[hold],device,mark,backend); seen[hold]=True
        va_sum+=predict_atoms(model,X,rows,device,mark,backend)/INNER_FOLDS
        del model; gc.collect(); mark()
        if backend=='cuda': torch.cuda.empty_cache()
    assert seen.all() and np.isfinite(train_pred).all() and np.isfinite(va_sum).all()
    # 検証は各MLPの存在確率・期待値の平均。平均したargmaxは分布のmodeではないため丸め期待値のみ評価。
    valid_pred=va_sum; valid_true=counts[codes[rows]].astype(np.float32)
    tr_metrics=atom_metrics(train_pred,counts[codes[train_rows]],unseen[codes[train_rows]])
    va_metrics=atom_metrics(valid_pred,valid_true,unseen[codes[rows]],mode=np.rint(valid_pred[:,:,1]).astype(np.int32)); va_metrics.pop('formula_exact_mode')
    va_metrics['count_out_of_range_rate']=float((valid_true>max_counts).any(axis=1).mean())
    va_metrics['predictor_seconds']=time.monotonic()-t0
    save_json(OUT/'atom_metrics.json',dict(oof_train=tr_metrics,validation=va_metrics)); print('ATOM METRICS',va_metrics,flush=True)
    per=[]
    for i,e in enumerate(elements):
        t=valid_true[:,i]; v=valid_pred[:,i,1]; b=valid_pred[:,i,0]>=TYPE_THRESHOLD; y=t>0
        tp=int((b&y).sum()); fp=int((b&~y).sum()); fn=int((~b&y).sum())
        per.append(dict(element=e,max_train_count=int(max_counts[i]),true_present=int(y.sum()),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn),count_mae=float(np.abs(v-t).mean()),count_mae_present=float(np.abs(v[y]-t[y]).mean()) if y.any() else None,count_exact_rounded=float((np.rint(v)==t).mean())))
    save_csv(OUT/'atom_per_element.csv',pd.DataFrame(per))
    # 補助情報はメモリ上に保持し、5条件で使い回す。正解情報はoracle専用。
    train_true=counts[codes[train_rows]].astype(np.float32); means,stds=mass_stats(X,train_rows)
    bins=np.asarray(top_mz1000,dtype=np.int32)
    summary=[]; shuffle=[]; beam_ix=np.sort(np.random.default_rng(SEED+99).choice(len(rows),min(BEAM_SAMPLES,len(rows)),replace=False))
    for condition in CONDITIONS:
        d=OUT/condition; d.mkdir(exist_ok=True); seed_everything()
        model=SparseSpectrumTransformer(vocab,pad,len(adduct_categories),means,stds,bins,seq.shape[1],condition,len(elem)).to(device)
        if backend=='cuda' and n_devices>1: model=nn.DataParallel(model,device_ids=list(range(n_devices)))
        if condition=='A_abs': tr=np.zeros((len(train_rows),1),dtype=np.float32); va=np.zeros((len(rows),1),dtype=np.float32)
        elif condition=='B_abs_type_pred': tr,va=train_pred[:,:,0],valid_pred[:,:,0]
        elif condition=='C_abs_count_pred': tr,va=train_pred[:,:,1],valid_pred[:,:,1]
        elif condition=='D_abs_type_oracle': tr,va=(train_true>0).astype(np.float32),(valid_true>0).astype(np.float32)
        elif condition=='E_abs_count_oracle': tr,va=train_true,valid_true
        else: raise ValueError(condition)
        train_ce=train_one(model,X,train_rows,seq,codes,tr,pad,device,mark,backend,d)
        df=eval_one(model,X,rows,seq,codes,va,pad,device,mark,backend,condition); save_csv(d/'shuffle_results.csv',df); shuffle.append(df); save_csv(OUT/'shuffle_summary.csv',pd.concat(shuffle,ignore_index=True))
        base=df.iloc[0]; rec=dict(condition=condition,train_ce=train_ce,val_ce=base.ce,token_accuracy=base.token_accuracy,mean_true_prob=base.mean_true_prob)
        summary.append(rec); save_csv(OUT/'summary.csv',pd.DataFrame(summary)); print(rec,flush=True)
        if RUN_BEAM:
            rec.update(eval_beam(model,X,rows[beam_ix],va[beam_ix],unique,codes,tok,seq.shape[1],device,mark,backend,d)); save_csv(OUT/'summary.csv',pd.DataFrame(summary))
        del model,tr,va; gc.collect(); mark()
        if backend=='cuda': torch.cuda.empty_cache()
    save_json(OUT/'runtime.json',dict(backend=backend,devices_used=n_devices,elapsed_seconds=time.monotonic()-START_TIME)); print(pd.DataFrame(summary).to_string(index=False),flush=True); print('FINISHED',OUT,flush=True)

if __name__=='__main__':
    main()
