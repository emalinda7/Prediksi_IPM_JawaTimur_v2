"""
ipm_model.py — Model BiGRU multi-horizon untuk web IPM Predictor Jawa Timur.

Logika diambil dari notebook 01_BiGRU_multihorizon.ipynb:
  • Input  : jendela 4 tahun × 5 fitur (AHH, HLS, RLS, Pengeluaran, IPM) basis LAMA + nomor wilayah (Embedding)
  • Output : ΔIPM kumulatif t+1, t+2, t+3 (terstandarisasi per horizon, μ & σ di target_params.json)
  • IPM prediksi = IPM resmi tahun asal (SP2020) + ΔIPM

Satu folder artefak = satu model:
  model_ipm_bigru.keras, scaler.pkl, target_params.json, region_map.json, model_metadata.json
"""

import os, json, random

import numpy as np
import pandas as pd

FEATURES  = ['AHH', 'HLS', 'RLS', 'Pengeluaran per Kapita Riil (Rp)', 'IPM']
TARGET    = 'IPM'
HORIZONS  = [1, 2, 3]
H         = len(HORIZONS)
SELECT_H  = [2, 3]          # horizon fokus (metrik utama = rata-rata h=2 dan h=3)
WINDOW    = 4
SEED      = 42
TAHUN_SP2020 = 2020         # tahun pertama data IPM Long Form SP2020

FILE_MODEL  = 'model_ipm_bigru.keras'
FILE_SCALER = 'scaler.pkl'


# ═══════════════════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════════════════

def perpanjang_seri(rows):
    """
    Lengkapi AHH & IPM basis lama yang kosong (atau ditandai diperpanjang) dengan
        X_lama(t) = X_lama(t-1) + [X_sp2020(t) - X_sp2020(t-1)]
    rows: list of dict (id_indikator, id_wilayah, tahun, ahh, ipm_aktual, ahh_sp2020, ipm_sp2020, diperpanjang)
    Return: list of (id_indikator, ahh, ipm_aktual) yang perlu di-UPDATE.
    """
    per_wil = {}
    for r in rows:
        per_wil.setdefault(r['id_wilayah'], []).append(r)

    updates = []
    for _, rs in per_wil.items():
        rs.sort(key=lambda r: int(r['tahun']))
        prev = None
        for r in rs:
            butuh = bool(r.get('diperpanjang')) or r.get('ahh') is None or r.get('ipm_aktual') is None
            if butuh and prev is not None and int(r['tahun']) == int(prev['tahun']) + 1:
                baru = {}
                for kol, kol_sp in (('ahh', 'ahh_sp2020'), ('ipm_aktual', 'ipm_sp2020')):
                    if None not in (prev.get(kol), r.get(kol_sp), prev.get(kol_sp)):
                        baru[kol] = round(float(prev[kol]) + float(r[kol_sp]) - float(prev[kol_sp]), 4)
                if len(baru) == 2:
                    if (r.get('ahh') is None or abs(float(r['ahh']) - baru['ahh']) > 1e-6 or
                            r.get('ipm_aktual') is None or abs(float(r['ipm_aktual']) - baru['ipm_aktual']) > 1e-6):
                        updates.append((r['id_indikator'], baru['ahh'], baru['ipm_aktual']))
                    r['ahh'], r['ipm_aktual'] = baru['ahh'], baru['ipm_aktual']
            prev = r
    return updates


def rows_ke_df(rows):
    """Baris DB (indikator_historis JOIN wilayah) -> DataFrame berkolom seperti notebook."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.rename(columns={
        'nama_wilayah': 'Kabupaten/Kota', 'tahun': 'Tahun', 'ahh': 'AHH', 'hls': 'HLS', 'rls': 'RLS',
        'pengeluaran': 'Pengeluaran per Kapita Riil (Rp)', 'ipm_aktual': 'IPM',
        'ahh_sp2020': 'AHH_sp2020', 'ipm_sp2020': 'IPM_sp2020'})
    df['Tahun'] = df['Tahun'].apply(lambda t: int(str(t)[:4]))
    for c in FEATURES + ['AHH_sp2020', 'IPM_sp2020']:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
    return df.sort_values(['Kabupaten/Kota', 'Tahun']).reset_index(drop=True)


def ipm_resmi(df):
    """IPM yang dipublikasikan BPS: SP2020 jika ada, selain itu basis lama."""
    return df['IPM_sp2020'].where(df['IPM_sp2020'].notna(), df['IPM'])


def bersihkan_untuk_latih(df):
    """Ambil wilayah dengan seri lengkap (tanpa nilai kosong) dan tahun berurutan."""
    df = df.dropna(subset=FEATURES)
    keep, buang = [], []
    for nama, g in df.groupby('Kabupaten/Kota'):
        th = g['Tahun'].sort_values().values
        if len(th) >= WINDOW + 1 and (np.diff(th) == 1).all():
            keep.append(nama)
        else:
            buang.append(nama)
    return df[df['Kabupaten/Kota'].isin(keep)].reset_index(drop=True), buang


# ═══════════════════════════════════════════════════════════════════════════
# SAMPEL & FOLD (identik dengan notebook CELL 3 & 3.2)
# ═══════════════════════════════════════════════════════════════════════════

def build_samples(df, region2id):
    rows = []
    for nama, g in df.groupby('Kabupaten/Kota'):
        g = g.sort_values('Tahun')
        vals, years = g[FEATURES].values, g['Tahun'].values
        ipm = g[TARGET].values
        ipm_sp = g['IPM_sp2020'].values if 'IPM_sp2020' in g else np.full(len(g), np.nan)
        for i in range(WINDOW - 1, len(g)):
            row = {'region_idx': region2id[nama], 'nama': nama, 'origin': int(years[i]),
                   'X_raw': vals[i - WINDOW + 1:i + 1], 'ipm_o': ipm[i], 'ipm_o_sp': ipm_sp[i]}
            for h in HORIZONS:
                row[f'y{h}'] = ipm[i + h] if i + h < len(g) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def make_fold(df, samples, known):
    """Latih: origin ≤ known-1, target ke-h hanya jika origin+h ≤ known. Evaluasi: origin = known.
    Scaler & μ/σ target di-fit dari data latih fold saja."""
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(df.loc[df.Tahun <= known, FEATURES])
    tr_s, ev_s = samples[samples.origin <= known - 1], samples[samples.origin == known]

    Yd  = np.column_stack([tr_s[f'y{h}'].values - tr_s.ipm_o.values for h in HORIZONS])
    Mtr = np.column_stack([tr_s.origin.values + h <= known for h in HORIZONS]) & np.isfinite(Yd)
    if (Mtr.sum(0) == 0).any():
        raise ValueError(f'Data latih untuk tahun asal {known} tidak cukup.')
    mu = np.array([Yd[Mtr[:, j], j].mean() for j in range(H)])
    sd = np.array([Yd[Mtr[:, j], j].std() for j in range(H)])
    sd = np.where(sd > 0, sd, 1.0)

    def pack(s, mask):
        if len(s) == 0:
            return None
        X = np.stack([scaler.transform(pd.DataFrame(x, columns=FEATURES)) for x in s.X_raw]).astype('float32')
        Yraw = np.column_stack([s[f'y{h}'].values for h in HORIZONS])
        M = mask & np.isfinite(Yraw)
        Z = np.where(M, ((Yraw - s.ipm_o.values[:, None]) - mu) / sd, 0.0)
        return {'X': X, 'r': s.region_idx.values.astype('int32'), 'y': Z.astype('float32'),
                'm': M.astype('float32'), 'y_raw': Yraw, 'ipm_o': s.ipm_o.values,
                'ipm_o_sp': s.ipm_o_sp.values, 'nama': s.nama.values, 'origin': s.origin.values}

    return {'known': known, 'mu': mu, 'sd': sd, 'scaler': scaler,
            'train': pack(tr_s, np.column_stack([tr_s.origin.values + h <= known for h in HORIZONS])),
            'eval': pack(ev_s, np.ones((len(ev_s), H), dtype=bool))}


# ═══════════════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════════════

def _tf():
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    return tf


def set_seed(s):
    tf = _tf()
    os.environ['PYTHONHASHSEED'] = str(s)
    random.seed(s); np.random.seed(s)
    tf.keras.utils.set_random_seed(s)


def build_bigru(n_regions, units=8, emb_dim=4, dropout=0.1, l2=1e-4, lr=1e-3):
    tf = _tf()
    from tensorflow.keras import layers, regularizers, Model

    def masked_mse(y_true, y_pred):
        y, m = y_true[:, :H], y_true[:, H:]
        per_h = tf.reduce_sum(m * tf.square(y - y_pred), axis=0) / tf.maximum(tf.reduce_sum(m, axis=0), 1.0)
        return tf.reduce_mean(per_h)

    reg = regularizers.l2(l2) if l2 > 0 else None
    seq_in = layers.Input(shape=(WINDOW, len(FEATURES)), name='seq')
    reg_in = layers.Input(shape=(1,), dtype='int32', name='region')
    h = layers.Bidirectional(layers.GRU(units, kernel_regularizer=reg, recurrent_regularizer=reg))(seq_in)
    e = layers.Flatten()(layers.Embedding(n_regions, emb_dim, embeddings_regularizer=reg)(reg_in))
    z = layers.Dropout(dropout)(layers.Concatenate()([h, e]))
    out = layers.Dense(H, kernel_regularizer=reg, name='delta_kumulatif')(z)
    m = Model([seq_in, reg_in], out, name='BiGRU_Embedding')
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=masked_mse)
    return m


def _mse_per_h(model, d):
    p = np.asarray(model([d['X'], d['r']], training=False))
    n = d['m'].sum(0)
    return np.where(n > 0, (d['m'] * (p - d['y']) ** 2).sum(0) / np.maximum(n, 1), np.nan)


def metrics(y_true, y_pred):
    err = y_true - y_pred
    return {'mae': float(np.mean(np.abs(err))),
            'rmse': float(np.sqrt(np.mean(err ** 2))),
            'mape': float(np.mean(np.abs(err / y_true)) * 100)}


def prediksi_lama(model, fold, part='eval'):
    d = fold[part]
    z = np.asarray(model.predict([d['X'], d['r']], verbose=0))
    return d['ipm_o'][:, None] + fold['mu'][None, :] + z * fold['sd'][None, :]


def kategori_bps(v):
    return 'Rendah' if v < 60 else 'Sedang' if v < 70 else 'Tinggi' if v < 80 else 'Sangat Tinggi'


class ModelIPM:
    """Model yang sudah dilatih, dimuat dari satu folder artefak."""

    def __init__(self, folder):
        tf = _tf()
        import joblib
        self.folder = folder
        self.model  = tf.keras.models.load_model(os.path.join(folder, FILE_MODEL), compile=False)
        self.scaler = joblib.load(os.path.join(folder, FILE_SCALER))
        with open(os.path.join(folder, 'region_map.json'), encoding='utf-8') as f:
            self.region2id = json.load(f)
        with open(os.path.join(folder, 'target_params.json'), encoding='utf-8') as f:
            tp = json.load(f)
        self.mu, self.sd = np.array(tp['mu']), np.array(tp['sd'])
        p = os.path.join(folder, 'model_metadata.json')
        self.meta = json.load(open(p, encoding='utf-8')) if os.path.exists(p) else {}

    def delta(self, nama, window_lama):
        """window_lama: array (4, 5) urutan FEATURES, basis lama. Return ΔIPM kumulatif (3,)."""
        if nama not in self.region2id:
            raise KeyError(f'Wilayah "{nama}" tidak ada dalam model.')
        X = self.scaler.transform(pd.DataFrame(np.asarray(window_lama, dtype=float), columns=FEATURES))
        X = X[None].astype('float32')
        r = np.array([[self.region2id[nama]]], dtype='int32')
        z = np.asarray(self.model.predict([X, r], verbose=0))[0]
        return z * self.sd + self.mu

    def forecast(self, nama, window_lama, ipm_dasar, tahun_asal):
        d = self.delta(nama, window_lama)
        return [{'horizon': h, 'tahun': int(tahun_asal) + h, 'delta': float(d[j]),
                 'ipm_prediksi': float(ipm_dasar + d[j])} for j, h in enumerate(HORIZONS)]


# ═══════════════════════════════════════════════════════════════════════════
# RETRAINING (dipanggil dari thread Flask)
# ═══════════════════════════════════════════════════════════════════════════

# ── Pengaturan tuning: SAMA PERSIS dengan notebook 01 (CELL 9, 11, 21, 24, 28) ──
INNER_START = 2016            # fold dalam (seleksi hyperparameter & epoch): 2016 .. tahun_akhir − min(SELECT_H)
TEST_START  = 2019            # fold luar (evaluasi): 2019 .. tahun_akhir − max(HORIZONS)
MAX_EPOCHS  = 150             # panjang kurva validasi tiap kombinasi
SMOOTH_W    = 5               # moving average kurva validasi gabungan
N_TRIALS    = 30
SEARCH_SPACE = {
    'units'     : [4, 8, 16, 32],
    'emb_dim'   : [2, 4, 8],
    'dropout'   : [0.0, 0.1, 0.2, 0.3],
    'l2'        : [0.0, 1e-5, 1e-4, 1e-3],
    'lr'        : [1e-4, 3e-4, 1e-3],
    'batch_size': [16, 32, 64],
}
TUNE_SEED = SEED              # TUNE_SEEDS = [SEED]
BT_SEEDS  = [0, 1, 2, 3, 4]   # SEEDS evaluasi
HP_KEYS   = ['units', 'emb_dim', 'dropout', 'l2', 'lr']
FOLDER_CACHE = 'tuning_cache'  # di dalam model_store: kurva validasi yang sudah dihitung (dipakai ulang)


def smooth(c, w=SMOOTH_W):
    c = np.asarray(c, dtype=float)
    if len(c) < w:
        return c
    return np.convolve(np.pad(c, (w // 2, w // 2), mode='edge'), np.ones(w) / w, mode='valid')


def kombinasi_acak(space, n, seed):
    rng_ = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        hp = {k: v[rng_.integers(len(v))] for k, v in space.items()}
        key = tuple(hp.values())
        if key not in seen:
            seen.add(key); out.append(hp)
    return out


def _hp_bersih(hp):
    return {k: (int(hp[k]) if k in ('units', 'emb_dim', 'batch_size') else float(hp[k]))
            for k in ('units', 'emb_dim', 'dropout', 'l2', 'lr', 'batch_size')}


def daftar_origin(tahun_akhir):
    inner = list(range(INNER_START, tahun_akhir - min(SELECT_H) + 1))
    test = list(range(TEST_START, tahun_akhir - max(HORIZONS) + 1))
    return inner, test


def pasangan_valid(O, inner):
    """(fold dalam v, horizon h) yang boleh dipakai memilih model untuk tahun asal O: v + h ≤ O (tanpa kebocoran)."""
    return [(v, h) for h in SELECT_H for v in inner if v + h <= O]


def pilih_konfigurasi(curves, trials, O, inner):
    pairs = pasangan_valid(O, inner)
    best = None
    for ci in range(len(trials)):
        kurva = smooth(np.mean([curves[(ci, v)][:, h - 1] for v, h in pairs], axis=0))
        ep = int(np.argmin(kurva))
        if best is None or kurva[ep] < best['skor']:
            best = {'skor': float(kurva[ep]), 'ci': ci, 'epoch': ep + 1, 'hp': _hp_bersih(trials[ci]),
                    'n_pasangan': len(pairs), 'kurva': kurva}
    return best


# ── Cache kurva validasi ────────────────────────────────────────────────────
# Kurva fold dalam v hanya bergantung pada data tahun ≤ v+3 (data latih ≤ v, target uji v+1..v+3).
# Sidik jari data itu disimpan; kalau data tahun tersebut tidak berubah, kurva dipakai ulang.

def sidik_data(df, v):
    """Sidik jari data tahun ≤ v+3. Ditulis manual (bukan to_csv) supaya hasilnya sama di Windows & Linux."""
    import hashlib
    sub = df[df.Tahun <= v + max(HORIZONS)].sort_values(['Kabupaten/Kota', 'Tahun'])
    baris = ['|'.join(sorted(str(r) for r in df['Kabupaten/Kota'].unique()))]
    for row in sub[['Kabupaten/Kota', 'Tahun'] + FEATURES].itertuples(index=False):
        baris.append(f'{row[0]}|{int(row[1])}|' + '|'.join(f'{float(x):.3f}' for x in row[2:]))
    return hashlib.sha1('\n'.join(baris).encode('utf-8')).hexdigest()


def _kunci_cache():
    return {'model': 'BiGRU', 'max_epochs': MAX_EPOCHS, 'tune_seed': TUNE_SEED, 'window': WINDOW,
            'horizons': HORIZONS, 'select_h': SELECT_H, 'features': FEATURES}


def muat_cache(folder):
    """Return (trials, curves{(ci,v): array}, sidik{v: hash}). Kosong jika belum ada / pengaturan berubah."""
    pj, pn = os.path.join(folder, 'kurva_BiGRU.json'), os.path.join(folder, 'kurva_BiGRU.npz')
    if not (os.path.exists(pj) and os.path.exists(pn)):
        return None, {}, {}
    with open(pj, encoding='utf-8') as f:
        meta = json.load(f)
    if meta.get('kunci') != _kunci_cache():
        return None, {}, {}
    z = np.load(pn)
    curves = {}
    for key in z.files:                      # nama: c{ci}_v{v}
        ci, v = key[1:].split('_v')
        curves[(int(ci), int(v))] = z[key]
    return meta['trials'], curves, {int(k): v for k, v in meta.get('sidik', {}).items()}


def simpan_cache(folder, trials, curves, sidik, sumber='web'):
    os.makedirs(folder, exist_ok=True)
    tmp = os.path.join(folder, 'kurva_BiGRU.tmp.npz')
    np.savez_compressed(tmp, **{f'c{ci}_v{v}': c for (ci, v), c in curves.items()})
    os.replace(tmp, os.path.join(folder, 'kurva_BiGRU.npz'))
    with open(os.path.join(folder, 'kurva_BiGRU.json'), 'w', encoding='utf-8') as f:
        json.dump({'kunci': _kunci_cache(), 'trials': trials, 'sidik': {str(k): v for k, v in sidik.items()},
                   'sumber': sumber}, f, indent=1)


def impor_ckpt_colab(path_pkl, df, folder_cache):
    """Ubah ckpt/ckpt_curves_BiGRU.pkl dari Colab menjadi cache web (sekali saja).
    df = data latih saat ini (harus sama dengan data yang dipakai di Colab)."""
    import pickle
    with open(path_pkl, 'rb') as f:
        ck = pickle.load(f)
    import ast
    kunci = ast.literal_eval(ck['kunci']) if isinstance(ck['kunci'], str) else ck['kunci']
    trials = [_hp_bersih(hp) for hp in kunci[1]]
    curves = {(int(ci), int(v)): np.asarray(c, dtype=float) for (ci, v), c in ck['curves'].items()}
    vs = sorted({v for _, v in curves})
    simpan_cache(folder_cache, trials, curves, {v: sidik_data(df, v) for v in vs}, sumber='colab')
    return len(curves), vs


# ── Latih ───────────────────────────────────────────────────────────────────

def latih_ulang(df, folder_out, folder_cache, lapor=None, cek_batal=None):
    """
    Retraining penuh, protokol sama dengan notebook 01 (nested rolling-origin CV):
      1. Kurva validasi 30 kombinasi × fold dalam (150 epoch). Kurva yang datanya tidak berubah diambil dari cache.
      2. Seleksi hyperparameter & epoch per tahun asal (kurva validasi gabungan, v + h ≤ O).
      3. Backtest fold luar 2019.. : model terpilih per tahun asal, 5 seed → metrik out-of-sample.
      4. Model final (seed 42) dengan konfigurasi terpilih untuk tahun asal terakhir → artefak di folder_out.
    lapor(event) dipanggil berkala; event berisi 'prog' (0–1) untuk progress bar.
    """
    tf = _tf()
    import joblib, time
    from tensorflow.keras.callbacks import Callback

    lapor = lapor or (lambda e: None)
    cek_batal = cek_batal or (lambda: False)
    t_mulai = time.time()

    regions = sorted(df['Kabupaten/Kota'].unique())
    region2id = {r: i for i, r in enumerate(regions)}
    samples = build_samples(df, region2id)
    tahun_akhir = int(df.Tahun.max())
    inner, test_origins = daftar_origin(tahun_akhir)
    if not test_origins:
        raise ValueError('Data belum cukup untuk backtest (butuh tahun asal ≥ 2019 dengan target 3 tahun).')
    folds = {v: make_fold(df, samples, v) for v in sorted(set(inner + test_origins + [tahun_akhir]))}

    # ── cache ──
    trials, curves, sidik_lama = muat_cache(folder_cache)
    pj = os.path.join(folder_cache, 'kurva_BiGRU.json')
    if not trials:
        if os.path.exists(pj):
            # cache ada tapi pengaturannya beda: simpan cadangan supaya tidak tertimpa
            import shutil, time as _t
            cad = folder_cache.rstrip('/\\') + '_cadangan_' + _t.strftime('%Y%m%d_%H%M%S')
            shutil.copytree(folder_cache, cad)
            lapor({'tipe': 'info', 'msg': f'Cache tuning di {folder_cache} tidak cocok dengan pengaturan sekarang; '
                                          f'dicadangkan ke {cad} lalu dihitung ulang.'})
        else:
            lapor({'tipe': 'info', 'msg': f'Cache tuning tidak ditemukan di {os.path.abspath(folder_cache)} '
                                          f'(butuh kurva_BiGRU.json & kurva_BiGRU.npz).'})
        trials = [_hp_bersih(hp) for hp in kombinasi_acak(SEARCH_SPACE, N_TRIALS, SEED)]
        curves, sidik_lama = {}, {}
    sidik_baru = {v: sidik_data(df, v) for v in inner}
    berubah = [v for v in inner if v in sidik_lama and sidik_lama[v] != sidik_baru[v]]
    if berubah and os.path.exists(pj):
        import shutil, time as _t
        cad = folder_cache.rstrip('/\\') + '_cadangan_' + _t.strftime('%Y%m%d_%H%M%S')
        shutil.copytree(folder_cache, cad)
        lapor({'tipe': 'info', 'msg': f'Cache lama dicadangkan ke {cad}.'})
    if berubah:
        lapor({'tipe': 'info', 'msg': f'Data berubah untuk fold dalam {berubah}: kurvanya dihitung ulang.'})
    for v in inner:                                   # buang kurva yang datanya berubah
        if sidik_lama.get(v) != sidik_baru[v]:
            for ci in range(len(trials)):
                curves.pop((ci, v), None)
    perlu = [(ci, v) for ci in range(len(trials)) for v in inner if (ci, v) not in curves]

    seleksi_estimasi = None
    # estimasi beban (dalam epoch) untuk progress bar; seleksi pasti baru diketahui setelah tuning
    beban_tuning = len(perlu) * MAX_EPOCHS
    lapor({'tipe': 'info', 'n_fold': len(test_origins), 'n_seed': len(BT_SEEDS),
           'msg': f'{len(samples)} sampel, {len(regions)} wilayah, tahun {int(df.Tahun.min())}–{tahun_akhir}. '
                  f'Fold dalam {inner[0]}–{inner[-1]}, fold luar (uji) {test_origins[0]}–{test_origins[-1]}.'})
    lapor({'tipe': 'info', 'msg': f'Kurva validasi: {len(trials) * len(inner) - len(perlu)} dari {len(trials) * len(inner)} '
                                  f'sudah ada di cache, {len(perlu)} perlu dihitung ({len(perlu) * MAX_EPOCHS} epoch).'})

    # beban backtest + final belum pasti sebelum seleksi; perkiraan ≈ 1 800 epoch (data 2025), dikoreksi setelah seleksi
    est_sisa = 1800 + 10
    state = {'selesai': 0, 'total': beban_tuning + est_sisa, 'maks': 0.0}

    def prog():
        p = min(state['selesai'] / max(state['total'], 1), 0.999)
        state['maks'] = max(state['maks'], p)          # progress tidak pernah mundur
        return state['maks']

    class Pantau(Callback):
        """Catat MSE per horizon tiap epoch (val dan/atau train) + lapor progress."""
        def __init__(self, fase, info, va=None, tr=None, n_epoch=1):
            super().__init__()
            self.fase, self.info, self.va, self.tr, self.n_epoch = fase, info, va, tr, n_epoch
            self.val_mse, self.train_mse = [], []

        def on_epoch_end(self, epoch, logs=None):
            if self.va is not None:
                self.val_mse.append(_mse_per_h(self.model, self.va))
            if self.tr is not None:
                self.train_mse.append(_mse_per_h(self.model, self.tr))
            state['selesai'] += 1
            if cek_batal():
                self.model.stop_training = True
            vl = float(np.nanmean(self.val_mse[-1][[h - 1 for h in SELECT_H]] / self.info['val_zero'][[h - 1 for h in SELECT_H]])) \
                if self.va is not None else None
            tl = float(np.nanmean(self.train_mse[-1])) if self.tr is not None else None
            lapor({'tipe': 'epoch', 'fase': self.fase, 'epoch': epoch + 1, 'epochs': self.n_epoch,
                   'train_loss': tl, 'val_loss': vl, 'prog': prog(), **{k: v for k, v in self.info.items() if k != 'val_zero'}})

    def latih(fold, hp, epochs, seed, fase, info, pakai_val=False, pakai_train=False):
        set_seed(seed); tf.keras.backend.clear_session()
        m = build_bigru(len(regions), **{k: hp[k] for k in HP_KEYS})
        tr, va = fold['train'], fold['eval'] if pakai_val else None
        cb = Pantau(fase, info, va=va, tr=tr if pakai_train else None, n_epoch=int(epochs))
        m.fit([tr['X'], tr['r']], np.hstack([tr['y'], tr['m']]).astype('float32'),
              epochs=int(epochs), batch_size=int(hp['batch_size']), verbose=0, shuffle=True, callbacks=[cb])
        return m, cb

    def batal():
        if cek_batal():
            raise RuntimeError('Retraining dibatalkan.')

    # ── 1. Kurva validasi (fold dalam) ──
    lapor({'tipe': 'fase', 'fase': 'tuning', 'prog': prog(),
           'msg': f'Tuning: {len(trials)} kombinasi × {len(inner)} fold dalam ({len(perlu)} kurva baru)'})
    sidik_simpan = {v: sidik_baru[v] for v in inner if any((ci, v) in curves for ci in range(len(trials)))}
    for no, (ci, v) in enumerate(perlu, start=1):
        batal()
        fold = folds[v]
        va = fold['eval']
        n = va['m'].sum(0)
        val_zero = np.where(n > 0, (va['m'] * va['y'] ** 2).sum(0) / np.maximum(n, 1), np.nan)
        info = {'kombinasi': ci + 1, 'n_kombinasi': len(trials), 'fold_dalam': v, 'kurva_ke': no, 'n_kurva': len(perlu),
                'val_zero': val_zero}
        m, cb = latih(fold, trials[ci], MAX_EPOCHS, TUNE_SEED, 'tuning', info, pakai_val=True)
        batal()
        curves[(ci, v)] = np.array(cb.val_mse) / val_zero[None, :]
        del m
        sidik_simpan[v] = sidik_baru[v]
        # checkpoint tiap kurva: kalau dibatalkan / server mati, retraining berikutnya lanjut dari sini
        simpan_cache(folder_cache, trials, curves,
                     {v2: s2 for v2, s2 in sidik_simpan.items() if any((c2, v2) in curves for c2 in range(len(trials)))})
        lapor({'tipe': 'kurva', 'msg': f'Kurva {no}/{len(perlu)}: kombinasi {ci + 1}, fold dalam {v} selesai',
               'prog': prog()})
    if perlu:
        simpan_cache(folder_cache, trials, curves, {v: sidik_baru[v] for v in inner})

    # ── 2. Seleksi ──
    seleksi = {O: pilih_konfigurasi(curves, trials, O, inner) for O in test_origins + [tahun_akhir]}
    for O in test_origins + [tahun_akhir]:
        s = seleksi[O]
        lapor({'tipe': 'seleksi', 'msg': f'Tahun asal {O}{" (forecast)" if O == tahun_akhir else ""}: '
                                         f'kombinasi {s["ci"] + 1} {s["hp"]} · epoch {s["epoch"]} · skor {s["skor"]:.4f}'})
    beban_bt = sum(seleksi[O]['epoch'] for O in test_origins) * len(BT_SEEDS)
    # sisa pekerjaan sebenarnya; skala ulang agar progress tetap naik mulus dari posisi sekarang
    sisa = beban_bt + seleksi[tahun_akhir]['epoch']
    p0 = min(state['maks'], 0.95)
    state['selesai'] = p0 * sisa / (1 - p0)              # progress lanjut dari posisi sekarang ke 100%
    state['total'] = state['selesai'] + sisa

    # ── 3. Backtest fold luar ──
    per_h = {h: {'mae': [], 'rmse': [], 'mape': [], 'drift_mae': [], 'drift_rmse': []} for h in HORIZONS}
    rinci = []
    uji_terakhir = None                                  # aktual vs prediksi ujian terakhir (untuk grafik dashboard)
    for k, O in enumerate(test_origins, start=1):
        fold, sel = folds[O], seleksi[O]
        ev = fold['eval']
        lapor({'tipe': 'fold', 'fold_ke': k, 'origin': O, 'prog': prog(),
               'msg': f'Backtest {k}/{len(test_origins)}: latih data ≤ {O}, uji {O + 1}–{O + max(HORIZONS)} '
                      f'(epoch {sel["epoch"]}, {len(BT_SEEDS)} seed)'})
        for j, h in enumerate(HORIZONS):
            ok = ev['m'][:, j] > 0
            if ok.any():
                md = metrics(ev['y_raw'][ok, j], ev['ipm_o'][ok] + fold['mu'][j])
                for _ in BT_SEEDS:                          # bobot sama dengan model (per seed × origin)
                    per_h[h]['drift_mae'].append(md['mae'])
                    per_h[h]['drift_rmse'].append(md['rmse'])
        yhat_sum = np.zeros_like(ev['y_raw'], dtype=float)
        for si, seed in enumerate(BT_SEEDS, start=1):
            batal()
            info = {'fold_ke': k, 'n_fold': len(test_origins), 'origin': O, 'seed': seed, 'seed_ke': si,
                    'n_seed': len(BT_SEEDS), 'val_zero': np.ones(H)}
            m, cb = latih(fold, sel['hp'], sel['epoch'], seed, 'backtest', info, pakai_train=True)
            yhat = prediksi_lama(m, fold)
            yhat_sum += yhat
            for j, h in enumerate(HORIZONS):
                ok = ev['m'][:, j] > 0
                if not ok.any():
                    continue
                mt = metrics(ev['y_raw'][ok, j], yhat[ok, j])
                for key in ('mae', 'rmse', 'mape'):
                    per_h[h][key].append(mt[key])
                rinci.append({'origin': O, 'seed': seed, 'h': h, **{key: round(mt[key], 4) for key in mt}})
            del m
        if O == test_origins[-1]:
            yhat_rata = yhat_sum / len(BT_SEEDS)
            data_uji = []
            for i, nama in enumerate(ev['nama']):
                for j, h in enumerate(HORIZONS):
                    if ev['m'][i, j] > 0:
                        data_uji.append({'nama': str(nama), 'h': h, 'tahun': int(O + h),
                                         'aktual': round(float(ev['y_raw'][i, j]), 4),
                                         'prediksi': round(float(yhat_rata[i, j]), 4)})
            uji_terakhir = {'tahun_asal': int(O), 'sumber': f'retraining web, rata-rata {len(BT_SEEDS)} seed',
                            'data': data_uji}

    metrik_h = {}
    for h in HORIZONS:
        v = per_h[h]
        metrik_h[str(h)] = {k: (round(float(np.mean(v[k])), 4) if v[k] else None) for k in v}

    # ── 4. Model final ──
    batal()
    sel_f = seleksi[tahun_akhir]
    hp_f, ep_f = sel_f['hp'], sel_f['epoch']
    lapor({'tipe': 'fase', 'fase': 'final', 'prog': prog(),
           'msg': f'Melatih model final pada semua data s.d. {tahun_akhir} (kombinasi {sel_f["ci"] + 1}, {ep_f} epoch, seed {SEED})'})
    final = folds[tahun_akhir]
    info = {'fold_ke': 0, 'val_zero': np.ones(H)}
    m, cb = latih(final, hp_f, ep_f, SEED, 'final', info, pakai_train=True)

    pt = prediksi_lama(m, final, 'train')
    tr = final['train']
    for j, h in enumerate(HORIZONS):
        ok = tr['m'][:, j] > 0
        mt = metrics(tr['y_raw'][ok, j], pt[ok, j])
        for key in ('mae', 'rmse', 'mape'):
            metrik_h[str(h)][f'{key}_train'] = round(mt[key], 4)

    def rata(key):
        vals = [metrik_h[str(h)].get(key) for h in SELECT_H]
        vals = [v for v in vals if v is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    # ── 5. Simpan artefak ──
    os.makedirs(folder_out, exist_ok=True)
    m.compile(optimizer='adam', loss='mse')      # loss khusus tidak ikut disimpan; muat dengan compile=False
    m.save(os.path.join(folder_out, FILE_MODEL))
    joblib.dump(final['scaler'], os.path.join(folder_out, FILE_SCALER))
    with open(os.path.join(folder_out, 'region_map.json'), 'w', encoding='utf-8') as f:
        json.dump(region2id, f, ensure_ascii=False, indent=2)
    with open(os.path.join(folder_out, 'target_params.json'), 'w', encoding='utf-8') as f:
        json.dump({'horizons': HORIZONS, 'mu': final['mu'].tolist(), 'sd': final['sd'].tolist()}, f, indent=2)

    tabel_seleksi = [{'tahun_asal': O, 'forecast': O == tahun_akhir, 'kombinasi': s['ci'] + 1, 'epoch': s['epoch'],
                      'skor_val': round(s['skor'], 4), 'n_pasangan': s['n_pasangan'], **s['hp']}
                     for O, s in seleksi.items()]
    # kurva train model final (MSE terstandarisasi; prediksi konstan ≈ 1, skala sama dengan skor validasi)
    tr_zero = np.where(tr['m'].sum(0) > 0, (tr['m'] * tr['y'] ** 2).sum(0) / np.maximum(tr['m'].sum(0), 1), np.nan)
    train_curve = [float(np.nanmean(x[[h - 1 for h in SELECT_H]] / tr_zero[[h - 1 for h in SELECT_H]])) for x in cb.train_mse]
    meta = {
        'model_name': 'BiGRU + Region Embedding (direct multi-horizon)', 'sumber': 'retraining web',
        'window_size': WINDOW, 'features': FEATURES, 'target': TARGET, 'horizons': HORIZONS,
        'tahun_asal': tahun_akhir, 'tahun_prediksi': [tahun_akhir + h for h in HORIZONS],
        'best_hyperparams': hp_f, 'best_epoch_final': ep_f, 'n_params': int(m.count_params()),
        'n_kabupaten': len(regions),
        'validation': f'Nested rolling-origin CV: fold dalam {inner[0]}–{inner[-1]} ({len(trials)} kombinasi, '
                      f'{MAX_EPOCHS} epoch), fold luar {test_origins}, seed {BT_SEEDS}',
        'seleksi': tabel_seleksi, 'backtest_rinci': rinci,
        'rmse_per_horizon': {str(h): metrik_h[str(h)]['rmse'] for h in HORIZONS},
        'metrik_per_horizon': metrik_h,
        'uji_terakhir': uji_terakhir,
        'versi_library': {'tensorflow': tf.__version__},
    }
    with open(os.path.join(folder_out, 'model_metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    r6 = lambda xs: [round(float(x), 6) for x in xs]
    return {
        'metrik_horizon': metrik_h,
        'mae': rata('mae'), 'rmse': rata('rmse'), 'mape': rata('mape'),
        'mae_train': rata('mae_train'), 'rmse_train': rata('rmse_train'), 'mape_train': rata('mape_train'),
        'loss_curve': {'loss': r6(train_curve), 'val_loss': r6(sel_f['kurva']), 'skala': 'validasi_gabungan',
                       'drift_val': 1.0, 'epoch_dipakai': ep_f},
        'hp': hp_f, 'epochs': ep_f, 'seleksi': tabel_seleksi,
        'n_kurva_baru': len(perlu), 'durasi_detik': round(time.time() - t_mulai, 1),
        'n_params': int(m.count_params()), 'tahun_asal': tahun_akhir, 'regions': regions,
    }


def kurva_validasi_colab(ckpt_curves, trials_hp, best_hp, inner_origins, final_o, smooth_w=5):
    """Kurva validasi gabungan (seleksi epoch) untuk konfigurasi terbaik dari checkpoint Colab."""
    ci = next(i for i, hp in enumerate(trials_hp)
              if all(np.isclose(float(hp[k]), float(best_hp[k])) for k in best_hp))
    pairs = [(v, h) for h in SELECT_H for v in inner_origins if v + h <= final_o]
    kurva = np.mean([ckpt_curves[(ci, v)][:, h - 1] for v, h in pairs], axis=0)
    if len(kurva) >= smooth_w:
        kurva = np.convolve(np.pad(kurva, (smooth_w // 2, smooth_w // 2), mode='edge'),
                            np.ones(smooth_w) / smooth_w, mode='valid')
    return kurva
