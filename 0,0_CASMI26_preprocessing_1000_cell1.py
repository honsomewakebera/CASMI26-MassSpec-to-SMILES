# ============================================================
# CASMI26 データ固定加工
# train/test読込 → 2003特徴作成 → x_train / x_test / y_train｜★変更箇所
# ============================================================

import os, gc, json                                             # ファイル操作・メモリ解放・JSON保存
import numpy as np                                              # 配列・数値計算
import pandas as pd                                             # 表形式データ処理
import pyarrow.parquet as pq                                    # parquetをbatch単位で読む

from collections import Counter                                 # m/zなどの出現回数を数える｜Counter：値ごとの出現回数を管理する辞書型


# ============================================================
# 1. 入出力パス
# ============================================================

TRAIN_PATH = "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet"  # 学習データ
TEST_PATH  = "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet"   # テストデータ

CACHE_DIR = "/kaggle/working/casmi_full_regression_1000"             # 加工結果を保存する場所｜500版とは別のフォルダに保存｜★変更箇所
os.makedirs(CACHE_DIR, exist_ok=True)                           # 保存先フォルダがなければ作る｜os.makedirs：ディレクトリ作成｜exist_ok=True：既存でもエラーにしない

X_TRAIN_PATH = f"{CACHE_DIR}/x_train.npy"                       # 全trainの2003特徴｜★変更箇所
X_TEST_PATH  = f"{CACHE_DIR}/x_test.npy"                        # testの2003特徴｜★変更箇所
Y_TRAIN_PATH = f"{CACHE_DIR}/y_train.parquet"                   # 正解normalized_smiles文字列
MZ_PATH      = f"{CACHE_DIR}/top_mz1000.npy"                     # 頻出fragment m/z上位1000｜★変更箇所
LOSS_PATH    = f"{CACHE_DIR}/top_loss1000.npy"                   # 頻出mass difference上位1000｜★変更箇所
ADDUCT_PATH  = f"{CACHE_DIR}/adduct_categories.json"            # adduct文字列→整数コード用カテゴリ一覧


# ============================================================
# 2. 全trainから頻出m/z / lossを数える
# ============================================================

def update_frequency(counter, rows, values):
    valid = np.isfinite(values) & (values >= 0)                 # NaN・inf・負値を除外する条件｜np.isfinite：有限値ならTrue｜&：両条件を満たす
    rows, values = rows[valid], values[valid]                    # 有効ピークだけ残す｜Boolean mask：Trueになった位置だけ取り出す

    if len(values) == 0:                                        # 有効ピークが1つもないか確認｜len：要素数を取得
        return                                                   # 何も数えず関数終了｜return：関数から処理を戻す

    codes = np.rint(values).astype(np.int32)                    # 連続m/zを最も近い整数Daへ丸める｜np.rint：小数を最近接整数へ丸める｜astype：型変換｜★注目箇所
    vmin = codes.min()                                          # このbatch内の最小bin番号｜.min：配列中の最小値を取得
    shifted = codes - vmin                                      # 最小binを0へずらす｜後の整数合成を0始まりで扱いやすくする
    base = int(shifted.max()) + 1                               # rowとbinを1整数へまとめるための幅｜.max：最大値取得｜int：Python整数へ変換

    keys = rows.astype(np.int64) * base + shifted.astype(np.int64)  # (スペクトル番号,bin)を1整数へ変換｜astype(np.int64)：大きな整数計算用64bit化
    codes = np.unique(keys) % base + vmin                       # 同一スペクトル内の同binを1票にする｜np.unique：重複削除｜%：余りからbin番号を復元｜★注目箇所

    vals, counts = np.unique(codes, return_counts=True)         # 各binが何スペクトルに出たか数える｜return_counts=True：値と出現回数を同時取得
    counter.update(dict(zip(vals.tolist(), counts.tolist())))   # 全batchの頻度へ加算｜zip：2配列を対応付ける｜dict：辞書化｜Counter.update：回数を累積


def find_top_bins(path, top_n=1000, batch_size=20000):  # ★変更箇所
    mz_counter = Counter()                                      # fragment m/zの出現スペクトル数を保存｜Counter：頻度集計用
    loss_counter = Counter()                                    # precursor-fragmentの質量差の出現スペクトル数を保存

    pf = pq.ParquetFile(path)                                   # parquetを一括RAM読込せず開く｜ParquetFile：batch読込可能なparquetオブジェクト

    for batch in pf.iter_batches(
        batch_size=batch_size,                                  # 2万行ずつ読み込む｜batch_size：1回に読む行数
        columns=["ms2_mzs", "precursor_mz"]):                   # 必要列だけ読む｜columns：読み込む列を限定

        df = batch.to_pandas()                                  # Arrow batchをDataFrameへ変換｜to_pandas：Arrow→pandas
        arrays = df["ms2_mzs"].to_numpy()                       # 各スペクトルの可変長m/z配列を取得｜to_numpy：Series→NumPy配列
        lengths = np.fromiter((len(x) for x in arrays), dtype=np.int32)  # 各スペクトルのピーク数｜np.fromiter：繰り返し結果からNumPy配列を作る

        if lengths.sum() == 0:                                  # batch全体にピークがないか確認｜sum：配列要素を合計
            continue                                             # このbatchを飛ばして次へ｜continue：現在のループだけ終了

        rows = np.repeat(np.arange(len(df), dtype=np.int32), lengths)    # 各ピークの所属スペクトル番号｜np.arange：0,1,2...を作る｜np.repeat：指定回数ずつ繰り返す
        mz = np.concatenate(arrays).astype(np.float64)           # 可変長m/z配列を1本へ連結｜np.concatenate：複数配列を結合｜float64：高精度浮動小数点
        precursor = np.repeat(df["precursor_mz"].to_numpy(), lengths)    # 各fragmentへ元イオンm/zを対応させる｜np.repeat：ピーク数分だけ値を複製

        update_frequency(mz_counter, rows, mz)                   # fragment m/zの頻度を集計｜上で定義したupdate_frequencyを実行｜★注目箇所
        update_frequency(loss_counter, rows, precursor - mz)     # 元イオン－fragmentの質量差を集計｜要素ごとの差を計算｜★注目箇所

    top_mz = [x for x, _ in mz_counter.most_common(top_n)]      # 頻出m/z上位1000を取得｜most_common：頻度順取得｜リスト内包表記：値だけ取り出す｜★変更箇所・★注目箇所
    top_loss = [x for x, _ in loss_counter.most_common(top_n)]  # 頻出質量差上位1000を取得｜_：使わない出現回数を受ける変数｜★変更箇所・★注目箇所

    return top_mz, top_loss                                     # 固定長特徴に使うbin一覧を返す｜return：複数値を呼出元へ返す


# ============================================================
# 3. 可変長スペクトル → 固定長1000特徴｜★変更箇所
# ============================================================

def make_spectrum_matrix(df, bins, mode="mz"):
    bins = np.asarray(bins, dtype=np.int32)                     # 使用する1000binをNumPy整数配列化｜np.asarray：既存データをNumPy配列として扱う｜★変更箇所
    values = np.zeros((len(df), len(bins)), dtype=np.float32)    # 行=スペクトル、列=binの全0行列｜np.zeros：0埋め配列を作る

    order = np.argsort(bins)                                    # binsを小さい順へ並べるための添字を取得｜np.argsort：ソート後のインデックス順を返す
    sorted_bins = bins[order]                                   # searchsorted用にbinを昇順化｜Fancy indexing：指定添字順に配列を取り出す

    mz_arrays = df["ms2_mzs"].to_numpy()                        # 各スペクトルのfragment m/z配列｜to_numpy：pandas→NumPy
    int_arrays = df["ms2_normalized_intensities"].to_numpy()    # 各fragmentの正規化強度配列
    precursor = df["precursor_mz"].to_numpy()                   # 各スペクトルの元イオンm/z

    lengths = np.fromiter((len(x) for x in mz_arrays), dtype=np.int32)  # 各スペクトルのピーク数｜np.fromiter：ジェネレータからNumPy配列作成

    if lengths.sum() == 0:                                      # 全スペクトルでピーク0か確認
        return values                                            # 全0特徴をそのまま返す

    rows = np.repeat(np.arange(len(df), dtype=np.int32), lengths)       # 各ピークの所属スペクトル番号｜np.repeat：各行番号をピーク数だけ繰り返す
    mz = np.concatenate(mz_arrays).astype(np.float64)            # 可変長m/zを1本へ連結｜np.concatenate：複数配列を結合
    intensity = np.concatenate(int_arrays).astype(np.float32)    # 可変長強度もm/zと同じ順で1本へ連結

    if mode == "loss":
        vals = np.repeat(precursor, lengths) - mz                # 元イオンとfragmentの質量差を使う｜np.repeat：各precursorをピーク数分複製
    else:
        vals = mz                                                 # fragment m/zそのものを使う

    valid = np.isfinite(vals) & (vals >= 0)                     # NaN・inf・負値を除外｜np.isfinite：有限値判定
    rows, vals, intensity = rows[valid], vals[valid], intensity[valid]  # 同じmaskで所属行・値・強度を同時に絞る

    codes = np.rint(vals).astype(np.int32)                      # m/zまたは質量差を整数bin化｜np.rint：最近接整数へ丸める｜astype：int32へ変換｜★注目箇所
    pos = np.searchsorted(sorted_bins, codes)                   # 各binが頻出bin一覧のどこに入るか探索｜np.searchsorted：昇順配列への挿入位置を二分探索

    valid = pos < len(sorted_bins)                              # 配列範囲外の位置を除外｜比較結果はBoolean配列
    idx = np.flatnonzero(valid)                                 # 有効ピークの元位置を取得｜np.flatnonzero：True/非0の添字を返す
    pos2 = pos[valid]                                           # 有効な候補位置だけ残す｜Boolean indexing

    hit = sorted_bins[pos2] == codes[valid]                     # 実際に頻出binと完全一致するか確認｜==：要素ごとの一致判定
    idx, pos2 = idx[hit], pos2[hit]                             # 完全一致しなかったピークを除外｜Boolean indexing

    cols = order[pos2]                                          # 昇順位置から元の頻出順位列へ戻す｜order：argsort前の列位置を保持｜★注目箇所

    np.maximum.at(values, (rows[idx], cols), intensity[idx])    # 同bin複数ピークなら最大強度｜np.maximum.at：指定位置を最大値で更新｜★注目箇所

    return values                                                # スペクトル数×1000特徴を返す｜shape=(行数,1000)｜★変更箇所


# ============================================================
# 4. precursor / adduct / neutral_mass
# ============================================================

def make_base_matrix(df, adduct_to_code):
    precursor = df["precursor_mz"].to_numpy(dtype=np.float32)   # 元イオンm/zをfloat32配列化｜to_numpy(dtype=)：NumPy変換と型指定

    adduct = (
        df["adduct"]
        .astype("string")                                       # adductを文字列型に統一｜astype：データ型変換
        .fillna("__MISSING__")                                  # 欠損も1カテゴリとして扱う｜fillna：NaNを指定値で置換
    )

    adduct_code = (
        adduct
        .map(adduct_to_code)                                    # adduct文字列を整数IDへ置換｜map：辞書などで値を対応付け
        .astype("int16")                                        # 少数カテゴリなので16bit整数化｜int16：-32768～32767
        .to_numpy()                                              # SeriesをNumPy配列化｜to_numpy：pandas→NumPy
    )

    neutral_mass = np.full(len(df), np.nan, dtype=np.float32)   # neutral_massをNaNで初期化｜np.full：指定値で全要素を埋める

    shifts = {
        "[M+H]+":    1.007276,                                  # precursor = M + H｜H付加分を後で引く
        "[M-H]-":   -1.007276,                                  # precursor = M - H｜負値を引くことでH分を戻す
        "[M+Na]+":  22.989218,                                  # precursor = M + Na
        "[M+K]+":   38.963158,                                  # precursor = M + K
        "[M+NH4]+": 18.033823                                   # precursor = M + NH4
    }

    for name, shift in shifts.items():                          # 対応adductを1種類ずつ処理｜dict.items：キーと値を同時取得
        mask = adduct.to_numpy() == name                        # 現adductに該当する行だけTrue｜Boolean mask：条件一致行を選択
        neutral_mass[mask] = precursor[mask].astype(np.float64) - shift  # 付加イオン質量を補正して元分子質量を推定｜maskで該当行だけ更新｜★注目箇所

    base = np.column_stack([
        precursor,                                               # 0列目：precursor_mz
        adduct_code.astype(np.float32),                          # 1列目：adduct整数コード
        neutral_mass                                             # 2列目：推定neutral_mass
    ]).astype(np.float32)                                       # 3特徴を1行列へまとめる｜np.column_stack：1次元配列を列方向へ結合

    return base                                                  # スペクトル数×3基本特徴を返す


# ============================================================
# 5. train/test共通adduct辞書
# ============================================================

def make_adduct_categories():
    train_adduct = pd.read_parquet(
        TRAIN_PATH,
        columns=["adduct"])["adduct"].astype("string").fillna("__MISSING__")     # trainのadductだけ読む｜read_parquet(columns=)：必要列だけ読込

    test_adduct = pd.read_parquet(
        TEST_PATH,
        columns=["adduct"])["adduct"].astype("string").fillna("__MISSING__")      # testのadductだけ読む

    categories = pd.unique(pd.concat([train_adduct, test_adduct])).tolist()      # train/test共通adduct一覧｜pd.concat：連結｜pd.unique：重複削除｜tolist：Python list化｜★注目箇所

    del train_adduct, test_adduct                               # 一時Seriesへの参照を削除｜del：変数を削除
    gc.collect()                                                 # 不要メモリを回収｜gc.collect：ガベージコレクションを明示実行

    return categories                                            # 共通カテゴリ順を返す


# ============================================================
# 6. parquetをbatch処理して2003特徴のmemmapへ保存｜★変更箇所
#
# 0        : precursor_mz
# 1        : adductコード
# 2        : neutral_mass
# 3:1003    : fragment m/z ×1000｜★変更箇所
# 1003:2003 : mass difference ×1000｜★変更箇所
# ============================================================

def build_feature_matrix(
    path,
    output_path,
    top_mz1000,  # ★変更箇所
    top_loss1000,  # ★変更箇所
    adduct_to_code,
    batch_size=10000):

    pf = pq.ParquetFile(path)                                   # 巨大parquetをbatch読込用に開く｜ParquetFile：全件をRAMへ載せず処理
    n_rows = pf.metadata.num_rows                               # parquet総行数を取得｜metadata.num_rows：保存済み行数メタ情報
    n_features = 2003                                           # 基本3＋m/z1000＋loss1000｜★変更箇所・★注目箇所

    temp_path = output_path + ".tmp"                            # ★変更箇所｜一時ファイルへ保存｜途中終了したファイルを完成品と区別する

    output = np.lib.format.open_memmap(
        temp_path,                                               # 一時保存する.npyファイル｜★変更箇所
        mode="w+",                                               # 新規作成＋読み書き可能｜w+：既存なら上書き
        dtype=np.float32,                                        # 各値4byteで保存
        shape=(n_rows, n_features))                              # ディスク上に全行×2003列を確保｜open_memmap：RAMに全展開しないNumPy配列｜★変更箇所

    start = 0                                                    # 現batchを書き込む開始行

    for batch_no, batch in enumerate(
        pf.iter_batches(
            batch_size=batch_size,                               # 1万スペクトルずつ読む｜iter_batches：parquet分割読込
            columns=[
                "precursor_mz",                                  # 基本特徴・loss計算に使用
                "adduct",                                        # neutral_mass補正に使用
                "ms2_mzs",                                       # fragment m/z
                "ms2_normalized_intensities"                     # fragment強度
            ]),
        1):                                                      # batch番号を1から数える｜enumerate(iterable,1)：番号付きループ

        df = batch.to_pandas()                                   # Arrow batchをDataFrameへ変換｜to_pandas：Arrow→pandas
        end = start + len(df)                                    # 現batchの書込終了位置を計算

        base = make_base_matrix(df, adduct_to_code)              # precursor/adduct/neutral_massの3特徴を作る
        mz = make_spectrum_matrix(df, top_mz1000, mode="mz")      # fragment m/zの頻出1000特徴を作る｜★変更箇所
        loss = make_spectrum_matrix(df, top_loss1000, mode="loss") # 元イオンとの差の頻出1000特徴を作る｜★変更箇所

        output[start:end, 0:3] = base                            # 現batchの先頭3列へ基本特徴を書込｜スライスstart:end：対象行範囲｜★注目箇所
        output[start:end, 3:1003] = mz                            # 3～1002列へm/z1000特徴を書込｜★変更箇所・★注目箇所
        output[start:end, 1003:2003] = loss                       # 1003～2002列へloss1000特徴を書込｜★変更箇所・★注目箇所

        if batch_no % 20 == 0:                                  # 20batchごとに進捗表示｜%：割り算の余り
            print(f"batch {batch_no:4d} : {end:,} / {n_rows:,}") # 進捗表示｜f文字列：変数を文字列へ埋込｜:,：桁区切り

        start = end                                               # 次batchの書込開始位置へ更新

        del df, base, mz, loss                                   # 処理済みbatch変数を削除｜del：参照を消す
        gc.collect()                                              # batchごとにメモリ回収｜gc.collect：不要オブジェクトを回収

    output.flush()                                                # memmap内容をディスクへ確定｜flush：未反映書込をファイルへ反映
    del output                                                    # memmapオブジェクトを削除
    os.replace(temp_path, output_path)                          # ★変更箇所｜全行の書込完了後に正式な保存名へ変更｜os.replace：ファイル名を置換
    gc.collect()                                                  # 残った不要メモリを回収


# ============================================================
# 7. キャッシュ作成
# ============================================================

if not os.path.exists(Y_TRAIN_PATH):                            # y_train未保存の場合だけ作る｜os.path.exists：ファイル存在確認｜not：真偽反転
    y_cache = pd.read_parquet(
        TRAIN_PATH,
        columns=["normalized_smiles"])                          # 正解SMILES列だけ読む｜columns指定：必要列だけ読み込む

    y_cache.to_parquet(Y_TRAIN_PATH, index=False)               # 生SMILESをparquet保存｜to_parquet：DataFrame保存｜index=False：行番号を保存しない

    del y_cache                                                  # 保存後の一時DataFrameを削除｜del：変数削除
    gc.collect()                                                 # メモリ回収｜gc.collect：不要オブジェクト回収


if not os.path.exists(ADDUCT_PATH):                             # adduct辞書が未保存なら作る
    adduct_categories = make_adduct_categories()                # train/test共通adductカテゴリ取得

    with open(ADDUCT_PATH, "w", encoding="utf-8") as f:         # JSONをUTF-8で書込用に開く｜with open：終了時に自動でファイルを閉じる
        json.dump(adduct_categories, f, ensure_ascii=False, indent=2)  # カテゴリ一覧をJSON保存｜json.dump：Python→JSON｜indent=2：整形


with open(ADDUCT_PATH, "r", encoding="utf-8") as f:             # 保存済みJSONを読込用に開く｜"r"：read
    adduct_categories = json.load(f)                            # JSONからPythonリストへ復元｜json.load：JSON→Python


adduct_to_code = {
    name: i                                                     # adduct文字列→整数IDの対応を作る
    for i, name in enumerate(adduct_categories)                 # カテゴリと0,1,2...を同時取得｜enumerate：番号と要素を返す
}


if not os.path.exists(MZ_PATH) or not os.path.exists(LOSS_PATH):  # m/zまたはloss bin未保存なら作る｜or：どちらかTrueならTrue
    top_mz1000, top_loss1000 = find_top_bins(TRAIN_PATH, top_n=1000) # 全trainから頻出1000binずつ算出｜★変更箇所・★注目箇所
    assert len(top_mz1000) == len(top_loss1000) == 1000          # ★変更箇所・★注目箇所｜両方のbin数が1000に達したことを確認してから保存

    np.save(MZ_PATH, np.asarray(top_mz1000, dtype=np.int32))     # m/z1000を.npy保存｜np.save：NumPy形式保存｜np.asarray：配列化｜★変更箇所
    np.save(LOSS_PATH, np.asarray(top_loss1000, dtype=np.int32)) # loss1000を.npy保存｜★変更箇所


top_mz1000 = np.load(MZ_PATH)                                    # 保存済みm/z1000を読込｜np.load：.npyをNumPy配列として読む｜★変更箇所
top_loss1000 = np.load(LOSS_PATH)                                # 保存済みloss1000を読込｜np.load：.npy読込｜★変更箇所

assert len(top_mz1000) == 1000, "絶対m/zのbin数が1000未満です"   # ★変更箇所・★注目箇所｜絶対m/zが1000種類あるか確認｜assert：条件を満たさない場合は停止
assert len(top_loss1000) == 1000, "相対m/z差のbin数が1000未満です" # ★変更箇所・★注目箇所｜相対m/z差が1000種類あるか確認｜assert：条件を満たさない場合は停止


if not os.path.exists(X_TRAIN_PATH):                            # 加工済みx_trainがなければ作る
    print("x_trainを全trainから作成")

    build_feature_matrix(
        TRAIN_PATH,                                              # 元train parquet
        X_TRAIN_PATH,                                            # 加工後.npy保存先
        top_mz1000,                                               # fragment m/z1000bin｜★変更箇所
        top_loss1000,                                             # 質量差1000bin｜★変更箇所
        adduct_to_code)                                          # adduct→整数ID辞書


if not os.path.exists(X_TEST_PATH):                             # 加工済みx_testがなければ作る
    print("x_testを作成")

    build_feature_matrix(
        TEST_PATH,                                               # 元test parquet
        X_TEST_PATH,                                             # 加工後.npy保存先
        top_mz1000,                                               # trainと同じm/z1000bin｜★変更箇所
        top_loss1000,                                             # trainと同じloss1000bin｜★変更箇所
        adduct_to_code)                                          # train/test共通adduct辞書


# ============================================================
# 8. 完成品
# ============================================================

x_train = np.load(X_TRAIN_PATH, mmap_mode="r")                  # 全train2003特徴を必要部分だけ読む｜np.load：.npy読込｜mmap_mode="r"：RAM全展開せず読取専用memmap｜★変更箇所
x_test = np.load(X_TEST_PATH, mmap_mode="r")                    # test2003特徴を必要部分だけ読む｜mmap_mode="r"：必要箇所のみディスクから取得｜★変更箇所

y_train = pd.read_parquet(
    Y_TRAIN_PATH)["normalized_smiles"].astype("string")         # 正解は生SMILES文字列のまま｜read_parquet：parquet読込｜astype("string")：文字列型へ統一


feature_names = (
    ["precursor_mz", "adduct_code", "neutral_mass"]             # 最初の基本3特徴
    + [f"mz_{x}" for x in top_mz1000]                            # m/z1000列名を作る｜リスト内包表記：各xから文字列を生成｜f文字列：値を埋込｜★変更箇所
    + [f"loss_{x}" for x in top_loss1000]                        # loss1000列名を作る｜リスト内包表記で1000個生成｜★変更箇所
)


assert len(x_train) == len(y_train)                             # 入力と正解の行数一致を確認｜assert：FalseならAssertionErrorで停止｜★注目箇所
assert x_train.shape[1] == 2003                                # trainが2003特徴か確認｜shape[1]：2次元配列の列数｜★変更箇所・★注目箇所
assert x_test.shape[1] == 2003                                 # testも2003特徴か確認｜shape：配列の各次元サイズ｜★変更箇所・★注目箇所


print("データ加工完了")
print("x_train :", x_train.shape, x_train.dtype)                # trainの行列サイズ・型を表示｜dtype：配列のデータ型
print("x_test  :", x_test.shape, x_test.dtype)                  # testの行列サイズ・型を表示
print("y_train :", y_train.shape, y_train.dtype)                # 生SMILESラベルの数・型を表示
print("labels  :", y_train.nunique())                           # 異なるSMILES数を表示｜nunique：ユニーク値数を数える
print("adducts :", len(adduct_categories))                      # adductカテゴリ数を表示｜len：要素数取得
