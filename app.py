"""
app.py — IPM Predictor Jawa Timur (versi model BiGRU multi-horizon 2–3 tahun)

Halaman:
  • Publik : Home, Prediksi (+ ekspor Excel), History (+ ekspor multi-simulasi PDF/Excel), Detail Prediksi
  • Admin  : Dashboard, Manajemen Data (+ edit profil wilayah), Riwayat Prediksi, Retraining (real-time), Konfigurasi

Model & data:
  • Model aktif = baris riwayat_model dengan is_aktif = 1; artefaknya di folder model_store/<file_model>/
  • indikator_historis.ahh & ipm_aktual = basis LAMA (input model, nyambung 2010–sekarang)
    indikator_historis.ahh_sp2020 & ipm_sp2020 = angka resmi BPS 2020+ (tampilan & dasar prediksi)
  • Satu prediksi = 3 horizon (t+1, t+2, t+3); fokus evaluasi horizon 2 dan 3
"""

from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, jsonify, abort, g
)
from werkzeug.security import check_password_hash
import mysql.connector
from functools import wraps
from decimal import Decimal
import os, json, io, csv, threading, traceback, logging, datetime, uuid, re, time

import ipm_model

# ─── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'ganti-dengan-secret-key')
try:
    app.json.sort_keys = False                 # urutan kolom ekspor Excel mengikuti urutan di kode (Flask ≥ 2.2)
except AttributeError:
    app.config['JSON_SORT_KEYS'] = False

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_STORE = os.path.join(BASE_DIR, 'model_store')

# ─── Database Config ───────────────────────────────────────────────────────────
DB_CONFIG = {
    'host':     os.environ.get('DB_HOST', 'localhost'),
    'user':     os.environ.get('DB_USER', 'root'),
    'password': os.environ.get('DB_PASS', ''),
    'database': os.environ.get('DB_NAME', 'ipm_jatim_v2'),
}


def get_db():
    return mysql.connector.connect(**DB_CONFIG)


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER UMUM
# ═══════════════════════════════════════════════════════════════════════════════

def thn(v):
    """Kolom YEAR bisa kembali sebagai int / date / str → int."""
    return int(str(v)[:4]) if v is not None else None


def fnum(v, nd=None):
    if v is None:
        return None
    v = float(v)
    return round(v, nd) if nd is not None else v


def jsonable(obj):
    """Ubah Decimal/datetime/bytes di hasil query jadi tipe JSON biasa."""
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.strftime('%Y-%m-%d %H:%M:%S') if isinstance(obj, datetime.datetime) else obj.isoformat()
    if isinstance(obj, bytes):
        return obj.decode('utf-8', 'ignore')
    return obj


def parse_json(v, default=None):
    if v is None:
        return default
    if isinstance(v, (dict, list)):
        return v
    try:
        return json.loads(v)
    except (TypeError, ValueError):
        return default


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'admin_id' not in session:
            if request.path.startswith('/api/'):
                return jsonify({'ok': False, 'msg': 'Sesi login habis. Silakan login ulang.'}), 401
            flash('Silakan login terlebih dahulu.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


# ─── Klasifikasi IPM (parameter_klasifikasi) ──────────────────────────────────

def get_klasifikasi_params():
    """Parameter klasifikasi dari DB (urut ambang_bawah). Fallback ke kategori BPS."""
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("""
            SELECT id_parameter, ambang_bawah, ambang_atas, kategori, warna_label
            FROM parameter_klasifikasi ORDER BY ambang_bawah ASC
        """)
        params = cur.fetchall(); cur.close(); conn.close()
        if params:
            return params
    except Exception:
        pass
    return [
        {'id_parameter': None, 'ambang_bawah': 0,  'ambang_atas': 60,  'kategori': 'Rendah',        'warna_label': '#FF0000'},
        {'id_parameter': None, 'ambang_bawah': 60, 'ambang_atas': 70,  'kategori': 'Sedang',        'warna_label': '#FFD700'},
        {'id_parameter': None, 'ambang_bawah': 70, 'ambang_atas': 80,  'kategori': 'Tinggi',        'warna_label': '#228B22'},
        {'id_parameter': None, 'ambang_bawah': 80, 'ambang_atas': 100, 'kategori': 'Sangat Tinggi', 'warna_label': '#006400'},
    ]


def get_kategori_ipm(nilai, params=None):
    """Kategori = parameter terakhir yang ambang_bawah-nya ≤ nilai (aman untuk nilai di sela 79,99–80)."""
    if nilai is None:
        return None
    if params is None:
        params = get_klasifikasi_params()
    urut = sorted(params, key=lambda x: float(x['ambang_bawah']))
    pilih = urut[0]['kategori'] if urut else None
    for p in urut:
        if float(nilai) >= float(p['ambang_bawah']):
            pilih = p['kategori']
    return pilih


def validate_params_no_overlap(params_list, exclude_id=None):
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        if exclude_id:
            cur.execute("SELECT id_parameter, ambang_bawah, ambang_atas, kategori FROM parameter_klasifikasi "
                        "WHERE id_parameter != %s ORDER BY ambang_bawah", (int(exclude_id),))
        else:
            cur.execute("SELECT id_parameter, ambang_bawah, ambang_atas, kategori FROM parameter_klasifikasi "
                        "ORDER BY ambang_bawah")
        existing = cur.fetchall(); cur.close(); conn.close()
        all_params = sorted(list(existing) + params_list, key=lambda x: float(x['ambang_bawah']))
        for a, b in zip(all_params, all_params[1:]):
            if float(a['ambang_atas']) > float(b['ambang_bawah']):
                return False, (f"Rentang '{a['kategori']}' ({a['ambang_bawah']}–{a['ambang_atas']}) overlap dengan "
                               f"'{b['kategori']}' ({b['ambang_bawah']}–{b['ambang_atas']}).")
        return True, ''
    except Exception as e:
        return False, str(e)


def klasifikasi_pill_class(kategori):
    k = (kategori or '').lower()
    if 'sangat' in k: return 'pill-sangat-tinggi'
    if 'tinggi' in k: return 'pill-tinggi'
    if 'sedang' in k: return 'pill-sedang'
    return 'pill-rendah'


app.jinja_env.filters['pill_class'] = klasifikasi_pill_class


def _kategori_jinja(nilai):
    if 'klas_params' not in g:
        g.klas_params = get_klasifikasi_params()
    return get_kategori_ipm(nilai, g.klas_params) if nilai is not None else ''


app.jinja_env.globals['kategori_ipm'] = _kategori_jinja


# ─── Model aktif ───────────────────────────────────────────────────────────────

_model_cache = {'folder': None, 'obj': None}
_model_lock = threading.Lock()


def get_model_row(id_model=None):
    """Baris riwayat_model: id tertentu, atau model aktif."""
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        if id_model:
            cur.execute("SELECT * FROM riwayat_model WHERE id_model = %s", (id_model,))
        else:
            cur.execute("SELECT * FROM riwayat_model WHERE is_aktif = 1 ORDER BY id_model DESC LIMIT 1")
        row = cur.fetchone(); cur.close(); conn.close()
    except Exception as e:
        logger.warning(f'get_model_row: {e}')
        return None
    if row:
        row['metrik_horizon'] = parse_json(row.get('metrik_horizon'), {}) or {}
        row['hyperparameter'] = parse_json(row.get('hyperparameter'), {}) or {}
        row['loss_curve']     = parse_json(row.get('loss_curve'), None)
    return row


def get_model_obj():
    """ModelIPM untuk model aktif (di-cache sampai model aktif berganti)."""
    row = get_model_row()
    if not row or not row.get('file_model'):
        raise RuntimeError('Belum ada model aktif. Jalankan migrasi_v2.sql atau lakukan retraining.')
    folder = os.path.join(MODEL_STORE, row['file_model'])
    if not os.path.isdir(folder):
        raise RuntimeError(f'Folder model "{row["file_model"]}" tidak ditemukan di model_store/.')
    with _model_lock:
        if _model_cache['folder'] != folder:
            _model_cache['obj'] = ipm_model.ModelIPM(folder)
            _model_cache['folder'] = folder
        return row, _model_cache['obj']


def get_model_stats(row=None):
    """Ringkasan metrik model (aktif atau baris tertentu) untuk kartu metrik."""
    row = row or get_model_row()
    if not row:
        return {'mape': None, 'mae': None, 'rmse': None, 'tgl_latih': '—', 'sumber': 'fallback',
                'id_model': None, 'horizon': {}, 'hp': {}, 'sumber_model': None}
    return {
        'id_model':  row['id_model'],
        'mape':      fnum(row.get('skor_mape'), 4),
        'mae':       fnum(row.get('skor_mae'), 4),
        'rmse':      fnum(row.get('skor_rmse'), 4),
        'mape_train': fnum(row.get('mape_train'), 4),
        'mae_train': fnum(row.get('mae_train'), 4),
        'rmse_train': fnum(row.get('rmse_train'), 4),
        'tgl_latih': row['tgl_latih'].strftime('%d %b %Y %H:%M') if row.get('tgl_latih') else '—',
        'sumber':    'database',
        'sumber_model': row.get('sumber'),
        'horizon':   row.get('metrik_horizon') or {},
        'hp':        row.get('hyperparameter') or {},
        'best_epoch': row.get('best_epoch'),
    }


# ─── Data historis ─────────────────────────────────────────────────────────────

def jalankan_perpanjang(conn):
    """Isi ulang AHH & IPM basis lama yang kosong / ditandai diperpanjang (setelah data berubah)."""
    cur = conn.cursor(dictionary=True)
    cur.execute("""SELECT id_indikator, id_wilayah, tahun, ahh, ipm_aktual, ahh_sp2020, ipm_sp2020, diperpanjang
                   FROM indikator_historis""")
    rows = cur.fetchall()
    for r in rows:
        r['tahun'] = thn(r['tahun'])
    updates = ipm_model.perpanjang_seri(rows)
    for id_ind, ahh, ipm in updates:
        cur.execute("UPDATE indikator_historis SET ahh = %s, ipm_aktual = %s WHERE id_indikator = %s",
                    (ahh, ipm, id_ind))
    cur.close()
    return len(updates)


def ambil_df_historis(hanya_aktif=False):
    conn = get_db(); cur = conn.cursor(dictionary=True)
    cur.execute(f"""
        SELECT w.id_wilayah, w.nama_wilayah, w.is_deleted,
               ih.tahun, ih.ahh, ih.hls, ih.rls, ih.pengeluaran, ih.ipm_aktual,
               ih.ahh_sp2020, ih.ipm_sp2020
        FROM indikator_historis ih
        JOIN wilayah w ON ih.id_wilayah = w.id_wilayah
        {'WHERE w.is_deleted = 0' if hanya_aktif else ''}
        ORDER BY w.nama_wilayah, ih.tahun
    """)
    rows = cur.fetchall(); cur.close(); conn.close()
    return ipm_model.rows_ke_df(rows)


def tahun_data_terakhir():
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT MAX(tahun) AS t FROM indikator_historis WHERE ipm_aktual IS NOT NULL")
        r = cur.fetchone(); cur.close(); conn.close()
        return thn(r['t']) if r and r['t'] else None
    except Exception:
        return None


# ─── Prediksi model (hasil_prediksi_model) ─────────────────────────────────────

def ambil_prediksi_model(id_model=None, hanya_aktif=True):
    """
    Forecast model per wilayah dalam bentuk satu baris per wilayah:
      {nama_wilayah, id_wilayah, ipm_dasar, tahun_dasar, h: {1: {...}, 2: {...}, 3: {...}}}
    Kategori dihitung ulang dari parameter_klasifikasi terkini.
    """
    conn = get_db(); cur = conn.cursor(dictionary=True)
    if not id_model:
        cur.execute("SELECT id_model FROM riwayat_model WHERE is_aktif = 1 ORDER BY id_model DESC LIMIT 1")
        r = cur.fetchone()
        id_model = r['id_model'] if r else None
    if not id_model:
        cur.close(); conn.close()
        return [], None, []
    cur.execute(f"""
        SELECT hp.id_wilayah, w.nama_wilayah, hp.tahun_prediksi, hp.horizon,
               hp.ipm_aktual, hp.ipm_prediksi, hp.batas_bawah, hp.batas_atas, hp.ipm_drift, hp.kategori
        FROM hasil_prediksi_model hp
        JOIN wilayah w ON hp.id_wilayah = w.id_wilayah
        WHERE hp.id_model = %s {'AND w.is_deleted = 0' if hanya_aktif else ''}
        ORDER BY w.nama_wilayah, hp.horizon
    """, (id_model,))
    rows = cur.fetchall(); cur.close(); conn.close()

    params = get_klasifikasi_params()
    per = {}
    tahun_list = set()
    for r in rows:
        key = r['id_wilayah']
        h = int(r['horizon'] or 1)
        t = thn(r['tahun_prediksi'])
        tahun_list.add(t)
        item = per.setdefault(key, {'id_wilayah': key, 'nama_wilayah': r['nama_wilayah'],
                                    'ipm_dasar': fnum(r['ipm_aktual'], 2),
                                    'tahun_dasar': t - h if t else None, 'h': {}})
        nilai = fnum(r['ipm_prediksi'], 2)
        item['h'][h] = {'tahun': t, 'ipm': nilai, 'bawah': fnum(r['batas_bawah'], 2),
                        'atas': fnum(r['batas_atas'], 2), 'drift': fnum(r['ipm_drift'], 2),
                        'kategori': get_kategori_ipm(nilai, params)}
    hasil = list(per.values())
    hmax = max((max(x['h']) for x in hasil if x['h']), default=3)
    hasil.sort(key=lambda x: -(x['h'].get(hmax, {}).get('ipm') or 0))
    return hasil, id_model, sorted(tahun_list)


# ─── Simulasi (hasil_uji_simulasi, 3 baris per simulasi) ───────────────────────

SQL_GRUP_SIMULASI = """
    SELECT hus.grup_simulasi,
           MIN(hus.id_prediksi) AS id_prediksi,
           w.id_wilayah, w.nama_wilayah,
           MAX(hus.tgl_simulasi) AS tgl_simulasi,
           MAX(hus.id_model) AS id_model,
           MAX(CASE WHEN hus.horizon = 1 THEN hus.tahun_prediksi END) AS tahun_h1,
           MAX(CASE WHEN hus.horizon = 2 THEN hus.tahun_prediksi END) AS tahun_h2,
           MAX(CASE WHEN hus.horizon = 3 THEN hus.tahun_prediksi END) AS tahun_h3,
           MAX(CASE WHEN hus.horizon = 1 THEN hus.nilai_prediksi END) AS ipm_h1,
           MAX(CASE WHEN hus.horizon = 2 THEN hus.nilai_prediksi END) AS ipm_h2,
           MAX(CASE WHEN hus.horizon = 3 THEN hus.nilai_prediksi END) AS ipm_h3,
           MAX(CASE WHEN hus.horizon = 1 THEN hus.kategori_ipm END) AS kategori_h1,
           MAX(CASE WHEN hus.horizon = 2 THEN hus.kategori_ipm END) AS kategori_h2,
           MAX(CASE WHEN hus.horizon = 3 THEN hus.kategori_ipm END) AS kategori_h3,
           MAX(hus.data_sequence) AS data_sequence
    FROM hasil_uji_simulasi hus
    JOIN wilayah w ON hus.id_wilayah = w.id_wilayah
    WHERE {where}
    GROUP BY hus.grup_simulasi, w.id_wilayah, w.nama_wilayah
"""


def query_grup_simulasi(cur, where_inner, params_inner, where_outer=None, params_outer=None,
                        limit=None, offset=0, order='tgl_simulasi DESC, id_prediksi DESC'):
    """Daftar simulasi (satu baris per grup). Return (rows, total)."""
    inner = SQL_GRUP_SIMULASI.format(where=' AND '.join(where_inner) or '1=1')
    outer_where = ' AND '.join(where_outer or []) or '1=1'
    params_all = list(params_inner) + list(params_outer or [])
    cur.execute(f"SELECT COUNT(*) AS total FROM ({inner}) t WHERE {outer_where}", params_all)
    total = cur.fetchone()['total']
    sql = f"SELECT * FROM ({inner}) t WHERE {outer_where} ORDER BY {order}"
    if limit:
        sql += " LIMIT %s OFFSET %s"
        params_all = params_all + [limit, offset]
    cur.execute(sql, params_all)
    rows = cur.fetchall()
    for r in rows:
        for h in (1, 2, 3):
            r[f'tahun_h{h}'] = thn(r[f'tahun_h{h}'])
            r[f'ipm_h{h}'] = fnum(r[f'ipm_h{h}'])
        r['data_sequence'] = parse_json(r.get('data_sequence'), [])
        r['tahun_prediksi'] = r['tahun_h3'] or r['tahun_h1']
        r['nilai_prediksi'] = r['ipm_h3']
        r['kategori_ipm'] = r['kategori_h3']
    return rows, total


def susun_infografis(cur, id_prediksi):
    """Semua data satu infografis simulasi (dipakai Detail Prediksi & Cetak PDF multi-simulasi)."""
    cur.execute("""
        SELECT hus.id_prediksi, hus.grup_simulasi, hus.id_model, hus.tgl_simulasi, hus.data_sequence,
               w.id_wilayah, w.nama_wilayah, w.deskripsi, w.url_logo, w.url_landmark
        FROM hasil_uji_simulasi hus JOIN wilayah w ON hus.id_wilayah = w.id_wilayah
        WHERE hus.id_prediksi = %s
    """, (id_prediksi,))
    base = cur.fetchone()
    if not base:
        return None

    if base['grup_simulasi']:
        cur.execute("""SELECT id_prediksi, horizon, tahun_prediksi, nilai_prediksi, batas_bawah, batas_atas, kategori_ipm
                       FROM hasil_uji_simulasi WHERE grup_simulasi = %s ORDER BY horizon""", (base['grup_simulasi'],))
    else:
        cur.execute("""SELECT id_prediksi, horizon, tahun_prediksi, nilai_prediksi, batas_bawah, batas_atas, kategori_ipm
                       FROM hasil_uji_simulasi WHERE id_prediksi = %s""", (id_prediksi,))
    prediksi = []
    for r in cur.fetchall():
        prediksi.append({'horizon': r['horizon'] or 1, 'tahun': thn(r['tahun_prediksi']),
                         'nilai': fnum(r['nilai_prediksi'], 2), 'bawah': fnum(r['batas_bawah'], 2),
                         'atas': fnum(r['batas_atas'], 2), 'kategori': r['kategori_ipm']})

    data_sequence = parse_json(base['data_sequence'], []) or []

    cur.execute("""
        SELECT tahun, ahh, hls, rls, pengeluaran, ipm_aktual, ahh_sp2020, ipm_sp2020
        FROM indikator_historis WHERE id_wilayah = %s ORDER BY tahun ASC
    """, (base['id_wilayah'],))
    historis, prev_lama = [], None
    for r in cur.fetchall():
        ipm_lama = fnum(r['ipm_aktual'])
        ipm_res = fnum(r['ipm_sp2020']) if r['ipm_sp2020'] is not None else ipm_lama
        tren = round(ipm_lama - prev_lama, 2) if (ipm_lama is not None and prev_lama is not None) else None
        historis.append({'tahun': thn(r['tahun']),
                         'ahh': fnum(r['ahh_sp2020']) if r['ahh_sp2020'] is not None else fnum(r['ahh']),
                         'hls': fnum(r['hls']), 'rls': fnum(r['rls']), 'pengeluaran': fnum(r['pengeluaran']),
                         'ipm': ipm_res, 'tren': tren, 'sp2020': r['ipm_sp2020'] is not None})
        prev_lama = ipm_lama

    stats = get_model_stats(get_model_row(base['id_model']) if base['id_model'] else None)

    labels = [str(h['tahun']) for h in historis]
    aktual = [h['ipm'] for h in historis]
    pred_series = [None] * len(historis)
    if historis and prediksi:
        pred_series[-1] = historis[-1]['ipm']          # sambungkan garis prediksi dari titik terakhir
    for p in prediksi:
        if str(p['tahun']) in labels:
            pred_series[labels.index(str(p['tahun']))] = p['nilai']
        else:
            labels.append(str(p['tahun'])); aktual.append(None); pred_series.append(p['nilai'])

    nama = base['nama_wilayah']
    jenis = 'KOTA' if nama.startswith('Kota ') else 'KABUPATEN'
    nama_pendek = nama.replace('Kabupaten ', '').replace('Kota ', '')
    return {
        'id_prediksi': base['id_prediksi'], 'grup': base['grup_simulasi'], 'tgl_simulasi': base['tgl_simulasi'],
        'id_wilayah': base['id_wilayah'], 'nama_wilayah': nama, 'jenis': jenis, 'nama_pendek': nama_pendek,
        'deskripsi': base['deskripsi'], 'url_logo': base['url_logo'], 'url_landmark': base['url_landmark'],
        'prediksi': prediksi, 'data_sequence': data_sequence, 'historis': historis, 'stats': stats,
        'tahun_awal': prediksi[0]['tahun'] if prediksi else None,
        'tahun_akhir': prediksi[-1]['tahun'] if prediksi else None,
        'chart': {'labels': labels, 'aktual': aktual, 'prediksi': pred_series},
    }


# ═══════════════════════════════════════════════════════════════════════════════
# AUTH
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return redirect(url_for('publik_home'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'admin_id' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        if not username or not password:
            flash('Username dan password tidak boleh kosong.', 'error')
            return render_template('login.html')
        try:
            conn = get_db(); cur = conn.cursor(dictionary=True)
            cur.execute('SELECT id_admin, username, password, nama_lengkap FROM admin WHERE username = %s', (username,))
            admin = cur.fetchone(); cur.close(); conn.close()
            if admin and check_password_hash(admin['password'], password):
                session.clear()
                session['admin_id']     = admin['id_admin']
                session['username']     = admin['username']
                session['nama_lengkap'] = admin['nama_lengkap']
                flash(f'Selamat datang, {admin["nama_lengkap"]}!', 'success')
                return redirect(url_for('dashboard'))
            flash('Username atau password salah.', 'error')
        except mysql.connector.Error as e:
            flash(f'Kesalahan koneksi database: {str(e)}', 'error')
    return render_template('login.html')


@app.route('/logout')
@login_required
def logout():
    session.clear()
    flash('Berhasil logout.', 'info')
    return redirect(url_for('login'))


# ═══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/dashboard')
@login_required
def dashboard():
    riwayat = []
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        riwayat, _ = query_grup_simulasi(cur, [], [], limit=10)
        cur.close(); conn.close()
    except Exception as e:
        logger.warning(f'dashboard riwayat: {e}')
    return render_template('dashboard.html', stats=get_model_stats(), riwayat=riwayat,
                           nama_admin=session.get('nama_lengkap', 'Admin'))


# ═══════════════════════════════════════════════════════════════════════════════
# 1. MANAJEMEN DATA HISTORIS
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/data-indikator')
@login_required
def data_indikator():
    conn = get_db(); cur = conn.cursor(dictionary=True)
    cur.execute("SELECT id_wilayah, nama_wilayah FROM wilayah WHERE is_deleted = 0 ORDER BY nama_wilayah")
    wilayah_list = cur.fetchall()
    cur.execute("""SELECT id_wilayah, nama_wilayah, is_deleted,
                          ((deskripsi IS NOT NULL AND deskripsi <> '') + (url_logo IS NOT NULL AND url_logo <> '')
                           + (url_landmark IS NOT NULL AND url_landmark <> '')) AS kelengkapan
                   FROM wilayah ORDER BY nama_wilayah""")
    wilayah_all = cur.fetchall()

    filter_wilayah = request.args.get('filter_wilayah', '').strip()
    filter_tahun   = request.args.get('filter_tahun', '').strip()
    page     = max(1, request.args.get('page', 1, type=int))
    per_page = request.args.get('per_page', 10, type=int)
    per_page = per_page if per_page in (5, 10, 20, 50, 100) else 10

    where, params = ['w.is_deleted = 0'], []
    if filter_wilayah:
        where.append('w.id_wilayah = %s'); params.append(filter_wilayah)
    if filter_tahun:
        where.append('ih.tahun = %s'); params.append(filter_tahun)
    where_sql = ' AND '.join(where)

    cur.execute(f"SELECT COUNT(*) AS total FROM indikator_historis ih JOIN wilayah w ON ih.id_wilayah = w.id_wilayah "
                f"WHERE {where_sql}", params)
    total_rows  = cur.fetchone()['total']
    total_pages = max(1, (total_rows + per_page - 1) // per_page)
    page        = min(page, total_pages)

    cur.execute(f"""
        SELECT ih.id_indikator, w.id_wilayah, w.nama_wilayah, ih.tahun, ih.ahh, ih.hls, ih.rls,
               ih.pengeluaran, ih.ipm_aktual, ih.ahh_sp2020, ih.ipm_sp2020, ih.diperpanjang
        FROM indikator_historis ih JOIN wilayah w ON ih.id_wilayah = w.id_wilayah
        WHERE {where_sql}
        ORDER BY w.nama_wilayah, ih.tahun DESC
        LIMIT %s OFFSET %s
    """, params + [per_page, (page - 1) * per_page])
    historis_list = cur.fetchall()
    for h in historis_list:
        h['tahun'] = thn(h['tahun'])

    cur.execute("SELECT DISTINCT tahun FROM indikator_historis ORDER BY tahun DESC")
    tahun_list = [thn(r['tahun']) for r in cur.fetchall()]
    cur.close(); conn.close()

    return render_template('manajemen_data.html',
                           wilayah_list=wilayah_list, wilayah_all=wilayah_all, historis_list=historis_list,
                           tahun_list=tahun_list, filter_wilayah=filter_wilayah, filter_tahun=filter_tahun,
                           page=page, total_pages=total_pages, total_rows=total_rows, per_page=per_page,
                           tahun_sp2020=ipm_model.TAHUN_SP2020,
                           nama_admin=session.get('nama_lengkap', 'Admin'))


@app.route('/api/indikator/export-excel')
@login_required
def api_export_excel():
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        filter_wilayah = request.args.get('filter_wilayah', '').strip()
        filter_tahun   = request.args.get('filter_tahun', '').strip()
        where, params = ['w.is_deleted = 0'], []
        if filter_wilayah:
            where.append('w.id_wilayah = %s'); params.append(filter_wilayah)
        if filter_tahun:
            where.append('ih.tahun = %s'); params.append(filter_tahun)
        cur.execute(f"""
            SELECT w.nama_wilayah, ih.tahun, ih.ahh, ih.hls, ih.rls, ih.pengeluaran, ih.ipm_aktual,
                   ih.ahh_sp2020, ih.ipm_sp2020, ih.diperpanjang
            FROM indikator_historis ih JOIN wilayah w ON ih.id_wilayah = w.id_wilayah
            WHERE {' AND '.join(where)}
            ORDER BY w.nama_wilayah, ih.tahun
        """, params)
        rows = cur.fetchall(); cur.close(); conn.close()
        data = [{
            'Kabupaten/Kota': r['nama_wilayah'],
            'Tahun': thn(r['tahun']),
            'AHH (resmi)': fnum(r['ahh_sp2020'] if r['ahh_sp2020'] is not None else r['ahh']),
            'HLS': fnum(r['hls']), 'RLS': fnum(r['rls']),
            'Pengeluaran per Kapita Riil (Rp)': fnum(r['pengeluaran']),
            'IPM (resmi)': fnum(r['ipm_sp2020'] if r['ipm_sp2020'] is not None else r['ipm_aktual']),
            'AHH basis lama': fnum(r['ahh']), 'IPM basis lama': fnum(r['ipm_aktual']),
            'AHH SP2020': fnum(r['ahh_sp2020']), 'IPM SP2020': fnum(r['ipm_sp2020']),
            'Basis lama diperpanjang': 'Ya' if r['diperpanjang'] else '',
        } for r in rows]
        return jsonify({'ok': True, 'data': data, 'total': len(data)})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


# ─── Wilayah ───────────────────────────────────────────────────────────────────

@app.route('/api/wilayah/tambah', methods=['POST'])
@login_required
def api_tambah_wilayah():
    data = request.get_json(force=True)
    nama = (data.get('nama_wilayah') or '').strip()
    if not nama:
        return jsonify({'ok': False, 'msg': 'Nama wilayah tidak boleh kosong.'}), 400
    try:
        conn = get_db(); cur = conn.cursor()
        cur.execute("INSERT INTO wilayah (nama_wilayah, is_deleted) VALUES (%s, 0)", (nama,))
        new_id = cur.lastrowid
        conn.commit(); cur.close(); conn.close()
        return jsonify({'ok': True, 'id_wilayah': new_id, 'nama_wilayah': nama})
    except mysql.connector.IntegrityError:
        return jsonify({'ok': False, 'msg': 'Nama wilayah sudah ada.'}), 409
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/wilayah/edit/<int:id_wilayah>', methods=['PUT'])
@login_required
def api_edit_wilayah(id_wilayah):
    data = request.get_json(force=True)
    nama = (data.get('nama_wilayah') or '').strip()
    if not nama:
        return jsonify({'ok': False, 'msg': 'Nama wilayah tidak boleh kosong.'}), 400
    try:
        conn = get_db(); cur = conn.cursor()
        cur.execute("UPDATE wilayah SET nama_wilayah = %s WHERE id_wilayah = %s", (nama, id_wilayah))
        conn.commit(); cur.close(); conn.close()
        return jsonify({'ok': True, 'msg': 'Nama tersimpan. Model aktif mengenali wilayah dari namanya, '
                                          'jadi lakukan retraining agar prediksi wilayah ini tetap berjalan.'})
    except mysql.connector.IntegrityError:
        return jsonify({'ok': False, 'msg': 'Nama wilayah sudah dipakai.'}), 409
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/wilayah/<int:id_wilayah>')
@login_required
def api_wilayah_detail(id_wilayah):
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT id_wilayah, nama_wilayah, deskripsi, url_logo, url_landmark FROM wilayah "
                    "WHERE id_wilayah = %s", (id_wilayah,))
        row = cur.fetchone(); cur.close(); conn.close()
        if not row:
            return jsonify({'ok': False, 'msg': 'Wilayah tidak ditemukan.'}), 404
        return jsonify({'ok': True, 'data': row})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/wilayah/deskripsi/<int:id_wilayah>', methods=['PUT'])
@login_required
def api_edit_deskripsi_wilayah(id_wilayah):
    """Pengembangan 4: edit teks deskripsi profil wilayah (tampil di Detail Prediksi)."""
    data = request.get_json(force=True)
    deskripsi = (data.get('deskripsi') or '').strip()
    if len(deskripsi) > 5000:
        return jsonify({'ok': False, 'msg': 'Deskripsi maksimal 5000 karakter.'}), 400
    try:
        conn = get_db(); cur = conn.cursor()
        cur.execute("UPDATE wilayah SET deskripsi = %s WHERE id_wilayah = %s", (deskripsi or None, id_wilayah))
        if cur.rowcount == 0:
            cur.execute("SELECT 1 FROM wilayah WHERE id_wilayah = %s", (id_wilayah,))
            if not cur.fetchone():
                cur.close(); conn.close()
                return jsonify({'ok': False, 'msg': 'Wilayah tidak ditemukan.'}), 404
        conn.commit(); cur.close(); conn.close()
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


# ─── Gambar wilayah (logo & landmark) ──────────────────────────────────────────
FOLDER_GAMBAR = {'logo': 'logo_wilayah', 'landmark': 'landmark_wilayah'}
MAKS_GAMBAR   = 3 * 1024 * 1024


def _jenis_gambar(data_bytes):
    """Deteksi format dari isi file (bukan dari nama), supaya file non-gambar ditolak."""
    if data_bytes[:8] == b'\x89PNG\r\n\x1a\n':
        return 'png'
    if data_bytes[:3] == b'\xff\xd8\xff':
        return 'jpg'
    if data_bytes[:4] == b'RIFF' and data_bytes[8:12] == b'WEBP':
        return 'webp'
    return None


def _path_static_milik(url, jenis):
    """Path file lokal untuk url gambar, hanya jika berada di folder gambar wilayah (aman untuk dihapus)."""
    if not url:
        return None
    rel = url.split('?')[0].lstrip('/')
    if not rel.startswith(f'static/{FOLDER_GAMBAR[jenis]}/'):
        return None
    path = os.path.normpath(os.path.join(BASE_DIR, rel))
    folder = os.path.normpath(os.path.join(BASE_DIR, 'static', FOLDER_GAMBAR[jenis]))
    return path if path.startswith(folder + os.sep) else None


@app.route('/api/wilayah/gambar/<int:id_wilayah>', methods=['POST'])
@login_required
def api_upload_gambar_wilayah(id_wilayah):
    """Unggah / ganti logo atau foto landmark wilayah (disimpan di static/logo_wilayah atau static/landmark_wilayah)."""
    jenis = request.form.get('jenis', '')
    if jenis not in FOLDER_GAMBAR:
        return jsonify({'ok': False, 'msg': 'Jenis gambar harus logo atau landmark.'}), 400
    f = request.files.get('file')
    if not f or not f.filename:
        return jsonify({'ok': False, 'msg': 'File gambar tidak ditemukan.'}), 400
    data_bytes = f.read(MAKS_GAMBAR + 1)
    if len(data_bytes) > MAKS_GAMBAR:
        return jsonify({'ok': False, 'msg': 'Ukuran gambar maksimal 3 MB.'}), 400
    ext = _jenis_gambar(data_bytes)
    if not ext:
        return jsonify({'ok': False, 'msg': 'Format harus PNG, JPG, atau WEBP.'}), 400
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute(f"SELECT nama_wilayah, url_{jenis} AS url_lama FROM wilayah WHERE id_wilayah = %s", (id_wilayah,))
        w = cur.fetchone()
        if not w:
            cur.close(); conn.close()
            return jsonify({'ok': False, 'msg': 'Wilayah tidak ditemukan.'}), 404

        nama = w['nama_wilayah'].replace('Kabupaten ', 'Kab_').replace('Kota ', 'Kota_')
        slug = re.sub(r'[^A-Za-z0-9_]+', '_', nama).strip('_') or f'wilayah_{id_wilayah}'
        folder = os.path.join(BASE_DIR, 'static', FOLDER_GAMBAR[jenis])
        os.makedirs(folder, exist_ok=True)
        nama_file = f'{slug}.{ext}'
        path_baru = os.path.join(folder, nama_file)

        lama = _path_static_milik(w['url_lama'], jenis)
        with open(path_baru, 'wb') as out:
            out.write(data_bytes)
        if lama and os.path.normpath(lama) != os.path.normpath(path_baru) and os.path.exists(lama):
            try:
                os.remove(lama)
            except OSError:
                pass

        url = f'/static/{FOLDER_GAMBAR[jenis]}/{nama_file}?v={int(datetime.datetime.now().timestamp())}'
        cur.execute(f"UPDATE wilayah SET url_{jenis} = %s WHERE id_wilayah = %s", (url, id_wilayah))
        conn.commit(); cur.close(); conn.close()
        return jsonify({'ok': True, 'url': url})
    except Exception as e:
        logger.error(traceback.format_exc())
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/wilayah/gambar/<int:id_wilayah>', methods=['DELETE'])
@login_required
def api_hapus_gambar_wilayah(id_wilayah):
    jenis = request.args.get('jenis', '')
    if jenis not in FOLDER_GAMBAR:
        return jsonify({'ok': False, 'msg': 'Jenis gambar harus logo atau landmark.'}), 400
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute(f"SELECT url_{jenis} AS url FROM wilayah WHERE id_wilayah = %s", (id_wilayah,))
        w = cur.fetchone()
        if not w:
            cur.close(); conn.close()
            return jsonify({'ok': False, 'msg': 'Wilayah tidak ditemukan.'}), 404
        cur.execute(f"UPDATE wilayah SET url_{jenis} = NULL WHERE id_wilayah = %s", (id_wilayah,))
        conn.commit(); cur.close(); conn.close()
        path = _path_static_milik(w['url'], jenis)
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/wilayah/hapus/<int:id_wilayah>', methods=['DELETE'])
@login_required
def api_hapus_wilayah(id_wilayah):
    try:
        conn = get_db(); cur = conn.cursor()
        cur.execute("UPDATE wilayah SET is_deleted = 1 WHERE id_wilayah = %s", (id_wilayah,))
        conn.commit(); cur.close(); conn.close()
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/wilayah/restore/<int:id_wilayah>', methods=['PUT'])
@login_required
def api_restore_wilayah(id_wilayah):
    try:
        conn = get_db(); cur = conn.cursor()
        cur.execute("UPDATE wilayah SET is_deleted = 0 WHERE id_wilayah = %s", (id_wilayah,))
        conn.commit(); cur.close(); conn.close()
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


# ─── Indikator ─────────────────────────────────────────────────────────────────

def _angka(v, wajib=True):
    if v is None or (isinstance(v, str) and not v.strip()):
        if wajib:
            raise ValueError('nilai kosong')
        return None
    return float(v)


def _cek_rentang(ahh=None, hls=None, rls=None, pengeluaran=None, ipm=None):
    if ahh is not None and not (0 < ahh < 120):  return 'AHH tidak valid (0–120).'
    if hls is not None and not (0 < hls < 30):   return 'HLS tidak valid (0–30).'
    if rls is not None and not (0 < rls < 20):   return 'RLS tidak valid (0–20).'
    if pengeluaran is not None and pengeluaran <= 0: return 'Pengeluaran harus > 0.'
    if ipm is not None and not (0 < ipm < 100):  return 'IPM tidak valid (0–100).'
    return None


@app.route('/api/indikator/edit/<int:id_indikator>', methods=['PUT'])
@login_required
def api_edit_indikator(id_indikator):
    data = request.get_json(force=True)
    try:
        hls  = _angka(data.get('hls'));  rls = _angka(data.get('rls'))
        pen  = _angka(data.get('pengeluaran'))
        ahh_sp = _angka(data.get('ahh_sp2020'), wajib=False)
        ipm_sp = _angka(data.get('ipm_sp2020'), wajib=False)
        ahh_l  = _angka(data.get('ahh'), wajib=False)
        ipm_l  = _angka(data.get('ipm_aktual'), wajib=False)
        err = _cek_rentang(ahh_l, hls, rls, pen, ipm_l) or _cek_rentang(ahh=ahh_sp, ipm=ipm_sp)
        if err:
            return jsonify({'ok': False, 'msg': err}), 400
        if (ahh_sp is None) != (ipm_sp is None):
            return jsonify({'ok': False, 'msg': 'AHH SP2020 dan IPM SP2020 harus diisi berpasangan.'}), 400

        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT diperpanjang FROM indikator_historis WHERE id_indikator = %s", (id_indikator,))
        row = cur.fetchone()
        if not row:
            cur.close(); conn.close()
            return jsonify({'ok': False, 'msg': 'Data tidak ditemukan.'}), 404
        if row['diperpanjang']:
            # basis lama dihitung ulang otomatis dari SP2020
            if ahh_sp is None:
                cur.close(); conn.close()
                return jsonify({'ok': False, 'msg': 'Baris ini memakai basis lama yang diperpanjang, '
                                                    'jadi AHH & IPM SP2020 wajib diisi.'}), 400
            cur.execute("""UPDATE indikator_historis SET hls=%s, rls=%s, pengeluaran=%s,
                           ahh_sp2020=%s, ipm_sp2020=%s WHERE id_indikator=%s""",
                        (hls, rls, pen, ahh_sp, ipm_sp, id_indikator))
        else:
            if ahh_l is None or ipm_l is None:
                cur.close(); conn.close()
                return jsonify({'ok': False, 'msg': 'AHH dan IPM basis lama wajib diisi.'}), 400
            cur.execute("""UPDATE indikator_historis SET ahh=%s, hls=%s, rls=%s, pengeluaran=%s, ipm_aktual=%s,
                           ahh_sp2020=%s, ipm_sp2020=%s WHERE id_indikator=%s""",
                        (ahh_l, hls, rls, pen, ipm_l, ahh_sp, ipm_sp, id_indikator))
        jalankan_perpanjang(conn)
        conn.commit(); cur.close(); conn.close()
        return jsonify({'ok': True})
    except (TypeError, ValueError) as e:
        return jsonify({'ok': False, 'msg': f'Data tidak valid: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/indikator/tambah-tahun', methods=['POST'])
@login_required
def api_tambah_tahun():
    """
    Tambah data satu tahun untuk semua wilayah aktif.
    Body: {tahun, data: [{id_wilayah, ahh, hls, rls, pengeluaran, ipm}]}
    Untuk tahun ≥ 2020, AHH & IPM yang diinput = angka resmi SP2020; basis lama dihitung otomatis.
    """
    data = request.get_json(force=True)
    tahun, rows = data.get('tahun'), data.get('data', [])
    if not tahun or not isinstance(rows, list) or not rows:
        return jsonify({'ok': False, 'msg': 'Data tidak lengkap.'}), 400
    try:
        tahun = int(tahun)
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT id_wilayah FROM wilayah WHERE is_deleted = 0")
        aktif_ids = {r['id_wilayah'] for r in cur.fetchall()}
        inserted = updated = 0; errors = []
        for r in rows:
            id_wil = int(r.get('id_wilayah', 0))
            if id_wil not in aktif_ids:
                continue
            try:
                ahh, hls, rls = _angka(r['ahh']), _angka(r['hls']), _angka(r['rls'])
                pen, ipm = _angka(r['pengeluaran']), _angka(r['ipm'])
            except (TypeError, ValueError, KeyError) as ve:
                errors.append(f'id_wilayah={id_wil}: {ve}'); continue
            err = _cek_rentang(ahh, hls, rls, pen, ipm)
            if err:
                errors.append(f'id_wilayah={id_wil}: {err}'); continue

            cur.execute("SELECT id_indikator FROM indikator_historis WHERE id_wilayah=%s AND tahun=%s", (id_wil, tahun))
            ada = cur.fetchone()
            if tahun >= ipm_model.TAHUN_SP2020:
                if ada:
                    cur.execute("""UPDATE indikator_historis SET hls=%s, rls=%s, pengeluaran=%s, ahh_sp2020=%s,
                                   ipm_sp2020=%s, diperpanjang = IF(ahh IS NULL OR diperpanjang = 1, 1, 0)
                                   WHERE id_indikator=%s""", (hls, rls, pen, ahh, ipm, ada['id_indikator']))
                    updated += 1
                else:
                    cur.execute("""INSERT INTO indikator_historis (id_wilayah, tahun, hls, rls, pengeluaran,
                                   ahh_sp2020, ipm_sp2020, diperpanjang) VALUES (%s,%s,%s,%s,%s,%s,%s,1)""",
                                (id_wil, tahun, hls, rls, pen, ahh, ipm))
                    inserted += 1
            else:
                if ada:
                    cur.execute("""UPDATE indikator_historis SET ahh=%s, hls=%s, rls=%s, pengeluaran=%s, ipm_aktual=%s,
                                   diperpanjang=0 WHERE id_indikator=%s""", (ahh, hls, rls, pen, ipm, ada['id_indikator']))
                    updated += 1
                else:
                    cur.execute("""INSERT INTO indikator_historis (id_wilayah, tahun, ahh, hls, rls, pengeluaran,
                                   ipm_aktual) VALUES (%s,%s,%s,%s,%s,%s,%s)""", (id_wil, tahun, ahh, hls, rls, pen, ipm))
                    inserted += 1
        n_ext = jalankan_perpanjang(conn)
        conn.commit(); cur.close(); conn.close()
        msg = f'{inserted} baris ditambah, {updated} baris diperbarui.'
        if n_ext:
            msg += f' {n_ext} nilai basis lama dihitung otomatis.'
        if errors:
            msg += f' {len(errors)} baris gagal: ' + '; '.join(errors[:3])
        return jsonify({'ok': True, 'msg': msg, 'inserted': inserted, 'updated': updated})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


def _parse_angka_csv(s):
    s = (s or '').strip()
    if not s:
        return None
    if ',' in s and '.' in s:            # 9.841,00
        s = s.replace('.', '').replace(',', '.')
    elif ',' in s:                        # 72,5
        s = s.replace(',', '.')
    return float(s)


@app.route('/api/indikator/import-csv', methods=['POST'])
@login_required
def api_import_csv():
    """
    CSV pemisah titik koma. Dua format diterima:
      (1) Format gabungan  : Kabupaten/Kota;Tahun;HLS;RLS;Pengeluaran per Kapita Riil (Rp);AHH_lama;IPM_lama;AHH_sp2020;IPM_sp2020
      (2) Format sederhana : Kabupaten/Kota;Tahun;AHH;HLS;RLS;Pengeluaran per Kapita Riil (Rp);IPM
          (tahun ≥ 2020 → AHH & IPM dianggap angka resmi SP2020, basis lama dihitung otomatis)
    """
    if 'file' not in request.files:
        return jsonify({'ok': False, 'msg': 'File tidak ditemukan.'}), 400
    f = request.files['file']
    if not f.filename.lower().endswith('.csv'):
        return jsonify({'ok': False, 'msg': 'Hanya file .csv yang diterima.'}), 400
    try:
        content = f.read().decode('utf-8-sig')
        reader = csv.DictReader(io.StringIO(content), delimiter=';')
        header = {h.strip().lower(): h for h in (reader.fieldnames or [])}

        def kol(*nama):
            for n in nama:
                if n.lower() in header:
                    return header[n.lower()]
            for h_low, h in header.items():
                if any(n.lower() in h_low for n in nama):
                    return h
            return None

        c_nama, c_tahun = kol('Kabupaten/Kota'), kol('Tahun')
        c_hls, c_rls, c_pen = kol('HLS'), kol('RLS'), kol('Pengeluaran')
        c_ahh_l, c_ipm_l = kol('AHH_lama'), kol('IPM_lama')
        c_ahh_sp, c_ipm_sp = kol('AHH_sp2020'), kol('IPM_sp2020')
        c_ahh = header.get('ahh'); c_ipm = header.get('ipm')
        if not (c_nama and c_tahun and c_hls and c_rls and c_pen):
            return jsonify({'ok': False, 'msg': 'Kolom wajib tidak lengkap (Kabupaten/Kota, Tahun, HLS, RLS, Pengeluaran).'}), 400
        if not ((c_ahh_l and c_ipm_l) or (c_ahh_sp and c_ipm_sp) or (c_ahh and c_ipm)):
            return jsonify({'ok': False, 'msg': 'Kolom AHH/IPM tidak ditemukan.'}), 400

        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT id_wilayah, nama_wilayah FROM wilayah WHERE is_deleted = 0")
        wilayah_map = {r['nama_wilayah'].strip().lower(): r['id_wilayah'] for r in cur.fetchall()}

        inserted = updated = skipped = 0
        for row in reader:
            nama = (row.get(c_nama) or '').strip()
            id_wil = wilayah_map.get(nama.lower())
            try:
                tahun = int(float((row.get(c_tahun) or '').strip()))
            except ValueError:
                skipped += 1; continue
            if not id_wil:
                skipped += 1; continue
            try:
                hls, rls = _parse_angka_csv(row.get(c_hls)), _parse_angka_csv(row.get(c_rls))
                pen = _parse_angka_csv(row.get(c_pen))
                ahh_l = _parse_angka_csv(row.get(c_ahh_l)) if c_ahh_l else None
                ipm_l = _parse_angka_csv(row.get(c_ipm_l)) if c_ipm_l else None
                ahh_sp = _parse_angka_csv(row.get(c_ahh_sp)) if c_ahh_sp else None
                ipm_sp = _parse_angka_csv(row.get(c_ipm_sp)) if c_ipm_sp else None
                if c_ahh and c_ipm and not (c_ahh_l or c_ahh_sp):
                    a, i = _parse_angka_csv(row.get(c_ahh)), _parse_angka_csv(row.get(c_ipm))
                    if tahun >= ipm_model.TAHUN_SP2020:
                        ahh_sp, ipm_sp = a, i
                    else:
                        ahh_l, ipm_l = a, i
            except (ValueError, TypeError):
                skipped += 1; continue
            if None in (hls, rls, pen) or (ahh_l is None and ahh_sp is None):
                skipped += 1; continue

            ext = 1 if (ahh_l is None or ipm_l is None) else 0
            cur.execute("SELECT id_indikator, ahh, ipm_aktual, diperpanjang FROM indikator_historis "
                        "WHERE id_wilayah=%s AND tahun=%s", (id_wil, tahun))
            ada = cur.fetchone()
            if ada:
                if ext:      # basis lama tidak ada di CSV → pertahankan yang lama kecuali memang diperpanjang
                    ext = 1 if (ada['diperpanjang'] or ada['ahh'] is None) else 0
                    ahh_l, ipm_l = (None, None) if ext else (fnum(ada['ahh']), fnum(ada['ipm_aktual']))
                cur.execute("""UPDATE indikator_historis SET ahh=%s, hls=%s, rls=%s, pengeluaran=%s, ipm_aktual=%s,
                               ahh_sp2020=%s, ipm_sp2020=%s, diperpanjang=%s WHERE id_indikator=%s""",
                            (ahh_l, hls, rls, pen, ipm_l, ahh_sp, ipm_sp, ext, ada['id_indikator']))
                updated += 1
            else:
                cur.execute("""INSERT INTO indikator_historis (id_wilayah, tahun, ahh, hls, rls, pengeluaran, ipm_aktual,
                               ahh_sp2020, ipm_sp2020, diperpanjang) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                            (id_wil, tahun, ahh_l, hls, rls, pen, ipm_l, ahh_sp, ipm_sp, ext))
                inserted += 1
        n_ext = jalankan_perpanjang(conn)
        conn.commit(); cur.close(); conn.close()
        msg = f'{inserted} baris ditambah, {updated} diperbarui, {skipped} dilewati.'
        if n_ext:
            msg += f' {n_ext} nilai basis lama dihitung otomatis.'
        return jsonify({'ok': True, 'inserted': inserted, 'updated': updated, 'skipped': skipped, 'msg': msg,
                        'redirect': url_for('retraining', auto_start=1)})
    except Exception as e:
        logger.error(traceback.format_exc())
        return jsonify({'ok': False, 'msg': f'Gagal memproses CSV: {str(e)}'}), 500


# ═══════════════════════════════════════════════════════════════════════════════
# 2. RIWAYAT PREDIKSI (admin)
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/riwayat-prediksi')
@login_required
def riwayat_prediksi():
    conn = get_db(); cur = conn.cursor(dictionary=True)
    filter_wilayah = request.args.get('filter_wilayah', '').strip()
    page     = max(1, request.args.get('page', 1, type=int))
    per_page = request.args.get('per_page', 10, type=int)
    per_page = per_page if per_page in (5, 10, 20, 50, 100) else 10

    where, params = ['w.is_deleted = 0'], []
    if filter_wilayah:
        where.append('hus.id_wilayah = %s'); params.append(filter_wilayah)

    _, total_rows = query_grup_simulasi(cur, where, params, limit=1)
    total_pages = max(1, (total_rows + per_page - 1) // per_page)
    page = min(page, total_pages)
    riwayat, _ = query_grup_simulasi(cur, where, params, limit=per_page, offset=(page - 1) * per_page)

    cur.execute("SELECT id_wilayah, nama_wilayah FROM wilayah WHERE is_deleted = 0 ORDER BY nama_wilayah")
    wilayah_list = cur.fetchall()
    cur.execute("SELECT DISTINCT tahun_prediksi FROM hasil_uji_simulasi ORDER BY tahun_prediksi")
    tahun_list = [thn(r['tahun_prediksi']) for r in cur.fetchall() if r['tahun_prediksi']]

    # ringkasan kategori: kategori horizon terjauh tiap simulasi
    cur.execute("""SELECT kategori_ipm, COUNT(*) AS jumlah FROM hasil_uji_simulasi
                   WHERE horizon = 3 AND kategori_ipm IS NOT NULL GROUP BY kategori_ipm""")
    kategori = {r['kategori_ipm']: r['jumlah'] for r in cur.fetchall()}
    cur.close(); conn.close()

    return render_template('riwayat_prediksi.html', riwayat=riwayat, wilayah_list=wilayah_list,
                           tahun_list=tahun_list, kategori=kategori, filter_wilayah=filter_wilayah,
                           filter_tahun='', page=page, total_pages=total_pages, total_rows=total_rows,
                           per_page=per_page, nama_admin=session.get('nama_lengkap', 'Admin'))


@app.route('/api/riwayat-prediksi/<int:id_prediksi>', methods=['DELETE'])
@login_required
def api_hapus_riwayat_prediksi(id_prediksi):
    """Hapus satu simulasi (ketiga horizon sekaligus)."""
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT grup_simulasi FROM hasil_uji_simulasi WHERE id_prediksi = %s", (id_prediksi,))
        r = cur.fetchone()
        if not r:
            cur.close(); conn.close()
            return jsonify({'ok': False, 'msg': 'Data tidak ditemukan.'}), 404
        if r['grup_simulasi']:
            cur.execute("DELETE FROM hasil_uji_simulasi WHERE grup_simulasi = %s", (r['grup_simulasi'],))
        else:
            cur.execute("DELETE FROM hasil_uji_simulasi WHERE id_prediksi = %s", (id_prediksi,))
        conn.commit(); cur.close(); conn.close()
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


# ═══════════════════════════════════════════════════════════════════════════════
# 3. DETAIL PREDIKSI
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/detail-prediksi/<int:id_prediksi>')
def detail_prediksi(id_prediksi):
    from_ctx = request.args.get('from', '').strip()
    if from_ctx == 'admin' and 'admin_id' not in session:
        flash('Silakan login terlebih dahulu.', 'warning')
        return redirect(url_for('login'))
    if not from_ctx:
        from_ctx = 'admin' if 'admin_id' in session else 'publik'
    is_publik = (from_ctx == 'publik')
    back_url, back_label = ((url_for('publik_history'), 'Riwayat Simulasi') if is_publik
                            else (url_for('riwayat_prediksi'), 'Riwayat Prediksi'))

    conn = get_db(); cur = conn.cursor(dictionary=True)
    info = susun_infografis(cur, id_prediksi)
    cur.close(); conn.close()
    if not info:
        abort(404)
    return render_template('detail_prediksi.html', info=info, infos=[info],
                           nama_admin=session.get('nama_lengkap', 'Admin'),
                           is_publik=is_publik, back_url=back_url, back_label=back_label)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. RETRAINING MODEL (real-time)
# ═══════════════════════════════════════════════════════════════════════════════

_STATE_AWAL = {
    'status': 'idle', 'progress': 0, 'fase': '', 'fold_ke': 0, 'n_fold': 0, 'mulai_ts': None,
    'current_epoch': 0, 'total_epochs': 0, 'epoch_dipakai': None, 'train_loss': None, 'val_loss': None,
    'segmen': '', 'kurva_ke': 0, 'n_kurva': 0, 'seleksi': None, 'durasi_detik': None,
    'history': [], 'metrik_horizon': None, 'mae': None, 'rmse': None, 'mape': None,
    'mae_train': None, 'rmse_train': None, 'mape_train': None, 'error_msg': '', 'id_model': None,
}
_retrain_state = {**_STATE_AWAL, 'history': [], 'logs': [], 'log_seq': 0}
_retrain_batal = threading.Event()
FOLDER_CACHE_TUNING = os.path.join(MODEL_STORE, ipm_model.FOLDER_CACHE)
_retrain_lock = threading.Lock()


def _update(**kwargs):
    with _retrain_lock:
        msg = kwargs.pop('log_msg', None)
        typ = kwargs.pop('log_type', 'info')
        _retrain_state.update(kwargs)
        if msg:
            _retrain_state['log_seq'] += 1
            _retrain_state['logs'].append({'seq': _retrain_state['log_seq'], 'msg': msg, 'type': typ})
            _retrain_state['logs'] = _retrain_state['logs'][-200:]


@app.route('/retraining')
@login_required
def retraining():
    auto_start = request.args.get('auto_start', 0, type=int)
    row = get_model_row()
    stats = get_model_stats(row)
    prediksi_list, latest_model_id, tahun_pred = [], None, []
    riwayat_model_list = []
    try:
        prediksi_list, latest_model_id, tahun_pred = ambil_prediksi_model()
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("""SELECT id_model, tgl_latih, skor_mape, mape_train, skor_mae, mae_train, skor_rmse, rmse_train,
                              best_epoch, sumber, is_aktif
                       FROM riwayat_model ORDER BY tgl_latih DESC LIMIT 6""")
        riwayat_model_list = cur.fetchall(); cur.close(); conn.close()
    except Exception as e:
        logger.warning(f'retraining query error: {e}')

    return render_template('retraining.html', auto_start=auto_start, stats=stats,
                           model_row=row, loss_curve=(row or {}).get('loss_curve'),
                           prediksi_list=prediksi_list, latest_model_id=latest_model_id,
                           latest_tgl=row['tgl_latih'] if row else None, tahun_pred=tahun_pred,
                           riwayat_model_list=riwayat_model_list,
                           tahun_data=tahun_data_terakhir(), cache_info=info_cache_tuning(),
                           seleksi_aktif=_seleksi_model(row),
                           nama_admin=session.get('nama_lengkap', 'Admin'))


def _seleksi_model(row):
    """Tabel seleksi hyperparameter per tahun asal dari model_metadata.json model aktif (jika ada)."""
    try:
        p = os.path.join(MODEL_STORE, (row or {}).get('file_model') or '', 'model_metadata.json')
        if os.path.exists(p):
            return json.load(open(p, encoding='utf-8')).get('seleksi')
    except Exception:
        pass
    return None


@app.route('/api/retraining/latest-pred')
@login_required
def api_retraining_latest_pred():
    try:
        rows, id_model, tahun = ambil_prediksi_model()
        return jsonify({'ok': True, 'data': rows, 'id_model': id_model, 'tahun_prediksi': tahun})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/retraining/cetak-pdf')
@login_required
def api_cetak_pdf():
    try:
        rows, id_model, tahun = ambil_prediksi_model()
        row = get_model_row(id_model) if id_model else None
        distribusi = {}
        for r in rows:
            k = r['h'].get(max(r['h']), {}).get('kategori') if r['h'] else '—'
            distribusi[k] = distribusi.get(k, 0) + 1
        model_info = {
            'id_model': id_model, 'jumlah_wilayah': len(rows), 'tahun_prediksi': tahun,
            'tgl_latih': row['tgl_latih'].strftime('%d %B %Y %H:%M') if row and row.get('tgl_latih') else '—',
            'metrik_horizon': (row or {}).get('metrik_horizon') or {},
        }
        return jsonify({'ok': True, 'data': rows, 'distribusi': distribusi, 'model_info': model_info})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


def baca_uji_terakhir(row):
    """Aktual vs prediksi pada ujian (backtest) terakhir untuk grafik dashboard.
    Urutan sumber: model_metadata.json model aktif → model_store/uji_terakhir.json (hasil Colab)."""
    kandidat = []
    if row and row.get('file_model'):
        kandidat.append(('meta', os.path.join(MODEL_STORE, row['file_model'], 'model_metadata.json')))
    kandidat.append(('file', os.path.join(MODEL_STORE, 'uji_terakhir.json')))
    for jenis, p in kandidat:
        try:
            if os.path.exists(p):
                isi = json.load(open(p, encoding='utf-8'))
                uji = isi.get('uji_terakhir') if jenis == 'meta' else isi
                if uji and uji.get('data'):
                    return uji
        except Exception as e:
            logger.warning(f'uji_terakhir ({p}): {e}')
    return None


@app.route('/api/retraining/viz-data')
@login_required
def api_retraining_viz_data():
    try:
        row = get_model_row()
        stats = get_model_stats(row)
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("""SELECT id_model, tgl_latih, skor_mape, mape_train, skor_mae, mae_train, skor_rmse, rmse_train,
                              sumber, is_aktif
                       FROM riwayat_model ORDER BY tgl_latih DESC LIMIT 6""")
        riwayat = []
        for r in cur.fetchall():
            riwayat.append({
                'id_model': r['id_model'], 'sumber': r['sumber'], 'is_aktif': r['is_aktif'],
                'tgl_latih': r['tgl_latih'].strftime('%d/%m/%y %H:%M') if r['tgl_latih'] else '—',
                'skor_mae': fnum(r['skor_mae'], 4), 'skor_rmse': fnum(r['skor_rmse'], 4),
                'skor_mape': fnum(r['skor_mape'], 4), 'mape_train': fnum(r['mape_train'], 4),
            })
        cur.close(); conn.close()
        return jsonify({
            'ok': True,
            'loss_curve': (row or {}).get('loss_curve'),
            'model_metrics': {
                'id_model': stats['id_model'], 'tgl_latih': stats['tgl_latih'], 'best_epoch': stats.get('best_epoch'),
                'sumber': stats.get('sumber_model'),
                'mape_test': stats['mape'], 'mae_test': stats['mae'], 'rmse_test': stats['rmse'],
                'mape_train': stats.get('mape_train'), 'mae_train': stats.get('mae_train'),
                'rmse_train': stats.get('rmse_train'),
            },
            'metrik_horizon': stats['horizon'],
            'uji_terakhir': baca_uji_terakhir(row),
            'riwayat': riwayat,
        })
    except Exception as e:
        logger.error(f'viz_data error: {e}')
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/retraining/progress')
@login_required
def api_retraining_progress():
    since = request.args.get('since', 0, type=int)
    with _retrain_lock:
        state = {k: v for k, v in _retrain_state.items() if k != 'logs'}
        state['history'] = list(_retrain_state['history'])
        state['logs'] = [l for l in _retrain_state['logs'] if l['seq'] > since]
    state['ok'] = True
    return jsonify(state)


@app.route('/api/retraining/reset', methods=['POST'])
@login_required
def api_retraining_reset():
    with _retrain_lock:
        if _retrain_state['status'] == 'running':
            return jsonify({'ok': False, 'msg': 'Tidak dapat reset saat training berjalan.'}), 409
    _reset_state('idle')
    return jsonify({'ok': True})


def _reset_state(status):
    with _retrain_lock:
        _retrain_state.update({**_STATE_AWAL, 'history': [], 'status': status})


@app.route('/api/retraining/batal', methods=['POST'])
@login_required
def api_retraining_batal():
    with _retrain_lock:
        if _retrain_state['status'] != 'running':
            return jsonify({'ok': False, 'msg': 'Tidak ada retraining yang berjalan.'}), 409
    _retrain_batal.set()
    _update(log_msg='Permintaan batal diterima, menghentikan setelah epoch ini...', log_type='warn')
    return jsonify({'ok': True})


def info_cache_tuning():
    """Ringkasan cache kurva tuning untuk ditampilkan di halaman retraining."""
    try:
        trials, curves, sidik = ipm_model.muat_cache(FOLDER_CACHE_TUNING)
        if not trials:
            return {'ada': False}
        vs = sorted({v for _, v in curves})
        p = os.path.join(FOLDER_CACHE_TUNING, 'kurva_BiGRU.json')
        sumber = json.load(open(p, encoding='utf-8')).get('sumber', 'web')
        return {'ada': True, 'n_kurva': len(curves), 'n_kombinasi': len(trials),
                'fold_dalam': f'{vs[0]}–{vs[-1]}' if vs else '—', 'sumber': sumber}
    except Exception as e:
        logger.warning(f'cache tuning: {e}')
        return {'ada': False}


@app.route('/api/retraining/start', methods=['POST'])
@login_required
def api_retraining_start():
    with _retrain_lock:
        if _retrain_state['status'] == 'running':
            return jsonify({'ok': False, 'msg': 'Training sedang berjalan.'}), 409
    _retrain_batal.clear()
    _reset_state('running')
    _update(mulai_ts=time.time(), log_msg='Mempersiapkan data...')
    t = threading.Thread(target=_run_retraining, args=(session.get('admin_id'),), daemon=True)
    t.start()
    return jsonify({'ok': True})


def _run_retraining(id_admin):
    """Thread retraining: muat data DB → tuning (cache) → seleksi → backtest 5 seed → model final → simpan → forecast."""
    try:
        _update(progress=3, fase='data', log_msg='Mengambil data historis dari database...')
        conn = get_db()
        n_ext = jalankan_perpanjang(conn); conn.commit(); conn.close()
        if n_ext:
            _update(log_msg=f'{n_ext} nilai AHH/IPM basis lama dihitung dari perubahan SP2020.')
        df_all = ambil_df_historis()
        df, dibuang = ipm_model.bersihkan_untuk_latih(df_all)
        if dibuang:
            _update(log_msg=f'Dilewati (data tidak lengkap/berurutan): {", ".join(dibuang)}', log_type='warn')
        if df.empty:
            raise RuntimeError('Data historis tidak cukup untuk training.')
        _update(progress=8, log_msg=f'Data siap: {len(df)} baris, {df["Kabupaten/Kota"].nunique()} wilayah, '
                                    f'{int(df.Tahun.min())}–{int(df.Tahun.max())}.', log_type='success')

        def lapor(e):
            t = e.get('tipe')
            prog = 10 + 80 * e['prog'] if 'prog' in e else None
            upd = {} if prog is None else {'progress': round(prog, 1)}
            if t == 'info':
                if 'n_fold' in e:
                    upd['n_fold'] = e['n_fold']
                _update(fase='sampel', log_msg=e['msg'], **upd)
            elif t == 'fase':
                _update(fase=e['fase'], fold_ke=0, log_msg=e['msg'], log_type='warn', **upd)
            elif t == 'kurva':
                _update(log_msg=e['msg'], **upd)
            elif t == 'seleksi':
                _update(log_msg=e['msg'], log_type='success')
            elif t == 'fold':
                _update(fase='backtest', fold_ke=e['fold_ke'], log_msg=e['msg'], log_type='warn', **upd)
            elif t == 'epoch':
                fase = e['fase']
                if fase == 'tuning':
                    segmen = f'tuning-{e["kurva_ke"]}'
                    judul = f'Tuning kurva {e["kurva_ke"]}/{e["n_kurva"]} · kombinasi {e["kombinasi"]} · fold dalam {e["fold_dalam"]}'
                elif fase == 'backtest':
                    segmen = f'bt-{e["fold_ke"]}-{e["seed_ke"]}'
                    judul = f'Backtest {e["fold_ke"]}/{e["n_fold"]} (asal {e["origin"]}) · seed {e["seed_ke"]}/{e["n_seed"]}'
                else:
                    segmen, judul = 'final', 'Model final'
                entry = {'epoch': e['epoch'],
                         'train_loss': round(e['train_loss'], 6) if e['train_loss'] is not None else None,
                         'val_loss': round(e['val_loss'], 6) if e['val_loss'] is not None else None}
                with _retrain_lock:
                    if _retrain_state.get('segmen') != segmen:      # kurva live = segmen yang sedang berjalan saja
                        _retrain_state['history'] = []
                    _retrain_state['history'].append(entry)
                log_msg = None
                if fase == 'backtest' and e['epoch'] == e['epochs']:
                    log_msg = f'[{judul}] selesai, {e["epochs"]} epoch — train loss {entry["train_loss"]:.5f}'
                elif fase == 'final':
                    log_msg = f'[Final] Epoch {e["epoch"]}/{e["epochs"]} — train loss {entry["train_loss"]:.5f}'
                _update(segmen=segmen, judul_segmen=judul, current_epoch=e['epoch'], total_epochs=e['epochs'],
                        kurva_ke=e.get('kurva_ke', 0), n_kurva=e.get('n_kurva', 0),
                        train_loss=entry['train_loss'], val_loss=entry['val_loss'], log_msg=log_msg, **upd)

        now = datetime.datetime.now()
        folder = f'web_{now.strftime("%Y%m%d_%H%M%S")}'
        hasil = ipm_model.latih_ulang(df, os.path.join(MODEL_STORE, folder), FOLDER_CACHE_TUNING,
                                      lapor=lapor, cek_batal=_retrain_batal.is_set)

        mh = hasil['metrik_horizon']
        _update(progress=91, metrik_horizon=mh, mae=hasil['mae'], rmse=hasil['rmse'], mape=hasil['mape'],
                mae_train=hasil['mae_train'], rmse_train=hasil['rmse_train'], mape_train=hasil['mape_train'],
                seleksi=hasil['seleksi'], epoch_dipakai=hasil['epochs'],
                log_msg=f'Backtest h=2–3 → MAE {hasil["mae"]:.4f}, RMSE {hasil["rmse"]:.4f}, MAPE {hasil["mape"]:.4f}%',
                log_type='success')
        for h in ('1', '2', '3'):
            m = mh[h]
            if m.get('mae') is not None:
                _update(log_msg=f'  h={h}: MAE {m["mae"]:.4f}, RMSE {m["rmse"]:.4f}, MAPE {m["mape"]:.4f}%')

        # ── simpan ke riwayat_model & jadikan aktif ──────────────────────────
        hp_simpan = {**hasil['hp'], 'epochs': hasil['epochs']}
        _update(progress=93, fase='simpan', log_msg='Menyimpan model & mengaktifkannya...')
        conn = get_db(); cur = conn.cursor()
        cur.execute("""
            INSERT INTO riwayat_model (id_admin, tgl_latih, skor_mape, mape_train, skor_mae, mae_train,
                skor_rmse, rmse_train, file_model, loss_curve, best_epoch, metrik_horizon, hyperparameter, sumber, is_aktif)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'web',0)
        """, (id_admin, now, hasil['mape'], hasil['mape_train'], hasil['mae'], hasil['mae_train'],
              hasil['rmse'], hasil['rmse_train'], folder, json.dumps(hasil['loss_curve']), hasil['epochs'],
              json.dumps(mh), json.dumps(hp_simpan)))
        new_id = cur.lastrowid
        # ── forecast semua wilayah aktif ─────────────────────────────────────
        _update(progress=96, fase='prediksi', log_msg='Menghasilkan prediksi 3 tahun untuk semua wilayah...')
        model = ipm_model.ModelIPM(os.path.join(MODEL_STORE, folder))
        params = get_klasifikasi_params()
        n = 0
        for nama, gdf in df_all.groupby('Kabupaten/Kota'):
            gdf = gdf.dropna(subset=ipm_model.FEATURES).sort_values('Tahun')
            if gdf['is_deleted'].iloc[0] or nama not in model.region2id or len(gdf) < ipm_model.WINDOW:
                continue
            last = gdf.iloc[-1]
            dasar = float(last['IPM_sp2020']) if not _isnan(last['IPM_sp2020']) else float(last['IPM'])
            hasil_fc = model.forecast(nama, gdf[ipm_model.FEATURES].tail(ipm_model.WINDOW).values, dasar, int(last['Tahun']))
            for fc in hasil_fc:
                h = fc['horizon']; rm = mh[str(h)].get('rmse') or 0
                cur.execute("""
                    INSERT INTO hasil_prediksi_model (id_model, id_wilayah, tahun_prediksi, horizon, ipm_aktual,
                        ipm_prediksi, batas_bawah, batas_atas, ipm_drift, error_persen, kategori)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,NULL,%s)
                """, (new_id, int(last['id_wilayah']), fc['tahun'], h, round(dasar, 2), round(fc['ipm_prediksi'], 4),
                      round(fc['ipm_prediksi'] - rm, 4), round(fc['ipm_prediksi'] + rm, 4),
                      round(dasar + float(model.mu[h - 1]), 4), get_kategori_ipm(fc['ipm_prediksi'], params)))
            n += 1
        cur.execute("UPDATE riwayat_model SET is_aktif = (id_model = %s)", (new_id,))
        conn.commit(); cur.close(); conn.close()

        with _model_lock:
            _model_cache['folder'] = None; _model_cache['obj'] = None

        _update(status='done', progress=100, fase='selesai', id_model=new_id, durasi_detik=hasil['durasi_detik'],
                log_msg=f'✅ Model #{new_id} aktif. Prediksi {n} wilayah tersimpan.', log_type='success')

    except ImportError as e:
        _update(status='error', error_msg=f'Library tidak tersedia: {e}', log_msg=f'❌ Import error: {e}', log_type='error')
    except Exception as e:
        if _retrain_batal.is_set():
            _update(status='error', error_msg='Dibatalkan', log_msg='⏹ Retraining dibatalkan. Kurva tuning yang sudah '
                    'selesai tetap tersimpan di cache, jadi retraining berikutnya melanjutkan dari situ.', log_type='warn')
            return
        logger.error(f'Retraining error:\n{traceback.format_exc()}')
        _update(status='error', error_msg=str(e), log_msg=f'❌ Error: {e}', log_type='error')


def _isnan(v):
    try:
        return v is None or v != v
    except Exception:
        return True


# ═══════════════════════════════════════════════════════════════════════════════
# 5. KONFIGURASI PARAMETER KLASIFIKASI
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/konfigurasi')
@login_required
def konfigurasi():
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT id_parameter, ambang_bawah, ambang_atas, kategori, warna_label "
                    "FROM parameter_klasifikasi ORDER BY ambang_bawah")
        params = cur.fetchall(); cur.close(); conn.close()
    except Exception:
        params = []
    return render_template('konfigurasi.html', params=params, nama_admin=session.get('nama_lengkap', 'Admin'))


def _baca_param(data):
    bb, ba = float(data.get('ambang_bawah', 0)), float(data.get('ambang_atas', 0))
    kat = str(data.get('kategori', '')).strip()
    if bb >= ba:
        return None, 'Batas bawah harus lebih kecil dari batas atas.'
    if not kat:
        return None, 'Nama kategori tidak boleh kosong.'
    if len(kat) > 50:
        return None, 'Nama kategori maksimal 50 karakter.'
    if bb < 0 or ba > 200:
        return None, 'Nilai rentang tidak realistis.'
    return (bb, ba, kat), None


@app.route('/api/parameter/tambah', methods=['POST'])
@login_required
def api_tambah_parameter():
    try:
        val, err = _baca_param(request.get_json(force=True))
        if err:
            return jsonify({'ok': False, 'msg': err}), 400
        bb, ba, kat = val
        valid, err = validate_params_no_overlap([{'ambang_bawah': bb, 'ambang_atas': ba, 'kategori': kat}])
        if not valid:
            return jsonify({'ok': False, 'msg': f'Terjadi overlap: {err}'}), 400
        conn = get_db(); cur = conn.cursor()
        cur.execute("INSERT INTO parameter_klasifikasi (ambang_bawah, ambang_atas, kategori) VALUES (%s, %s, %s)",
                    (bb, ba, kat))
        new_id = cur.lastrowid
        conn.commit(); cur.close(); conn.close()
        return jsonify({'ok': True, 'id_parameter': new_id})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/parameter/edit/<int:id_parameter>', methods=['PUT'])
@login_required
def api_edit_parameter(id_parameter):
    try:
        val, err = _baca_param(request.get_json(force=True))
        if err:
            return jsonify({'ok': False, 'msg': err}), 400
        bb, ba, kat = val
        valid, err = validate_params_no_overlap([{'ambang_bawah': bb, 'ambang_atas': ba, 'kategori': kat}],
                                                exclude_id=id_parameter)
        if not valid:
            return jsonify({'ok': False, 'msg': f'Terjadi overlap: {err}'}), 400
        conn = get_db(); cur = conn.cursor()
        cur.execute("UPDATE parameter_klasifikasi SET ambang_bawah=%s, ambang_atas=%s, kategori=%s "
                    "WHERE id_parameter=%s", (bb, ba, kat, id_parameter))
        conn.commit(); cur.close(); conn.close()
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/parameter/hapus/<int:id_parameter>', methods=['DELETE'])
@login_required
def api_hapus_parameter(id_parameter):
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT COUNT(*) AS total FROM parameter_klasifikasi")
        if cur.fetchone()['total'] <= 1:
            cur.close(); conn.close()
            return jsonify({'ok': False, 'msg': 'Minimal harus ada 1 parameter klasifikasi.'}), 400
        cur.execute("DELETE FROM parameter_klasifikasi WHERE id_parameter = %s", (id_parameter,))
        conn.commit(); cur.close(); conn.close()
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/parameter/reapply', methods=['POST'])
@login_required
def api_parameter_reapply():
    try:
        params = get_klasifikasi_params()
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT id_prediksi, nilai_prediksi FROM hasil_uji_simulasi")
        sim = cur.fetchall()
        for r in sim:
            cur.execute("UPDATE hasil_uji_simulasi SET kategori_ipm = %s WHERE id_prediksi = %s",
                        (get_kategori_ipm(float(r['nilai_prediksi'] or 0), params), r['id_prediksi']))
        cur.execute("SELECT id_uji, ipm_prediksi FROM hasil_prediksi_model")
        mdl = cur.fetchall()
        for r in mdl:
            cur.execute("UPDATE hasil_prediksi_model SET kategori = %s WHERE id_uji = %s",
                        (get_kategori_ipm(float(r['ipm_prediksi'] or 0), params), r['id_uji']))
        conn.commit(); cur.close(); conn.close()
        return jsonify({'ok': True, 'updated_simulasi': len(sim), 'updated_model': len(mdl)})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


# ═══════════════════════════════════════════════════════════════════════════════
# API UMUM (admin)
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/api/stats')
@login_required
def api_stats():
    return jsonify(jsonable(get_model_stats()))


@app.route('/api/wilayah/list')
@login_required
def api_wilayah_list():
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT id_wilayah, nama_wilayah FROM wilayah WHERE is_deleted = 0 ORDER BY nama_wilayah")
        rows = cur.fetchall(); cur.close(); conn.close()
        return jsonify({'ok': True, 'data': rows})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/indikator/<int:id_wilayah>/latest')
@login_required
def api_indikator_latest(id_wilayah):
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("""SELECT tahun, ahh, hls, rls, pengeluaran, ipm_aktual, ahh_sp2020, ipm_sp2020
                       FROM indikator_historis WHERE id_wilayah = %s ORDER BY tahun DESC LIMIT 1""", (id_wilayah,))
        row = cur.fetchone(); cur.close(); conn.close()
        if not row:
            return jsonify({'ok': False, 'msg': 'Data tidak ditemukan.'}), 404
        return jsonify({'ok': True, 'data': jsonable(row)})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/indikator/wilayah-aktif-latest')
@login_required
def api_wilayah_aktif_latest():
    """Wilayah aktif + indikator tahun terakhirnya (angka resmi) untuk form tambah satu tahun."""
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("""
            SELECT w.id_wilayah, w.nama_wilayah, ih.tahun AS tahun_terakhir,
                   COALESCE(ih.ahh_sp2020, ih.ahh) AS ahh, ih.hls, ih.rls, ih.pengeluaran,
                   COALESCE(ih.ipm_sp2020, ih.ipm_aktual) AS ipm
            FROM wilayah w
            LEFT JOIN indikator_historis ih ON ih.id_wilayah = w.id_wilayah
                AND ih.tahun = (SELECT MAX(tahun) FROM indikator_historis WHERE id_wilayah = w.id_wilayah)
            WHERE w.is_deleted = 0
            ORDER BY w.nama_wilayah
        """)
        rows = cur.fetchall(); cur.close(); conn.close()
        for r in rows:
            r['tahun_terakhir'] = thn(r['tahun_terakhir'])
        return jsonify({'ok': True, 'data': jsonable(rows)})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


# ═══════════════════════════════════════════════════════════════════════════════
# HALAMAN PUBLIK
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/home')
def publik_home():
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT DISTINCT tahun FROM indikator_historis ORDER BY tahun DESC")
        tahun_list = [thn(r['tahun']) for r in cur.fetchall()]

        filter_tahun = request.args.get('tahun', tahun_list[0] if tahun_list else None, type=int)
        search   = request.args.get('search', '').strip()
        page     = max(1, request.args.get('page', 1, type=int))
        per_page = request.args.get('per_page', 10, type=int)
        per_page = per_page if per_page in (10, 25, 50) else 10

        where, params = ['w.is_deleted = 0'], []
        if filter_tahun:
            where.append('ih.tahun = %s'); params.append(filter_tahun)
        if search:
            where.append('w.nama_wilayah LIKE %s'); params.append(f'%{search}%')
        where_sql = ' AND '.join(where)

        cur.execute(f"SELECT COUNT(*) AS total FROM indikator_historis ih JOIN wilayah w ON ih.id_wilayah = w.id_wilayah "
                    f"WHERE {where_sql}", params)
        total_rows  = cur.fetchone()['total']
        total_pages = max(1, (total_rows + per_page - 1) // per_page)
        page        = min(page, total_pages)

        cur.execute(f"""
            SELECT w.nama_wilayah, ih.tahun, COALESCE(ih.ahh_sp2020, ih.ahh) AS ahh, ih.hls, ih.rls,
                   ih.pengeluaran, COALESCE(ih.ipm_sp2020, ih.ipm_aktual) AS ipm_aktual
            FROM indikator_historis ih JOIN wilayah w ON ih.id_wilayah = w.id_wilayah
            WHERE {where_sql}
            ORDER BY w.nama_wilayah
            LIMIT %s OFFSET %s
        """, params + [per_page, (page - 1) * per_page])
        historis_list = cur.fetchall()
        cur.close(); conn.close()
    except Exception as e:
        logger.error(f'publik_home error: {e}\n{traceback.format_exc()}')
        tahun_list = []; historis_list = []; filter_tahun = None
        total_rows = 0; total_pages = 1; search = ''; per_page = 10; page = 1

    return render_template('publik_home.html', stats=get_model_stats(), tahun_list=tahun_list,
                           filter_tahun=filter_tahun, search=search, historis_list=historis_list,
                           total_rows=total_rows, total_pages=total_pages, page=page, per_page=per_page,
                           tahun_sp2020=ipm_model.TAHUN_SP2020)


def _data_simulasi_default():
    """Tahun jendela input (4 tahun terakhir) & tahun prediksi untuk form simulasi."""
    t_akhir = tahun_data_terakhir() or 2025
    jendela = list(range(t_akhir - ipm_model.WINDOW + 1, t_akhir + 1))
    return jendela, [t_akhir + h for h in ipm_model.HORIZONS]


@app.route('/prediksi')
def publik_prediksi():
    try:
        prediksi_list, id_model, tahun_pred = ambil_prediksi_model()
        row = get_model_row(id_model) if id_model else None
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT id_wilayah, nama_wilayah FROM wilayah WHERE is_deleted = 0 ORDER BY nama_wilayah")
        wilayah_list = cur.fetchall()
        cur.close(); conn.close()
        tgl_model = row['tgl_latih'] if row else None
    except Exception as e:
        logger.error(f'publik_prediksi error: {e}')
        prediksi_list, wilayah_list, tahun_pred, tgl_model, row = [], [], [], None, None

    jendela, tahun_sim = _data_simulasi_default()
    tahun_pred = tahun_pred or tahun_sim
    return render_template('publik_prediksi.html', prediksi_list=prediksi_list, wilayah_list=wilayah_list,
                           tahun_pred=tahun_pred, tahun_jendela=jendela, tahun_sim=tahun_sim,
                           tahun_dasar=tahun_pred[0] - 1 if tahun_pred else None,
                           tgl_model=tgl_model, stats=get_model_stats(row))


@app.route('/api/publik/prediksi-excel')
def api_publik_prediksi_excel():
    """Pengembangan 2: seluruh hasil prediksi 38 kab/kota untuk diekspor ke Excel (SheetJS di browser)."""
    try:
        rows, id_model, tahun = ambil_prediksi_model()
        row = get_model_row(id_model) if id_model else None
        data = []
        for i, r in enumerate(rows, 1):
            d = {'No': i, 'Kabupaten/Kota': r['nama_wilayah'], f'IPM {r["tahun_dasar"]} (Aktual)': r['ipm_dasar']}
            for h in sorted(r['h']):
                x = r['h'][h]
                d[f'IPM {x["tahun"]} (Prediksi)'] = x['ipm']
                d[f'Rentang {x["tahun"]}'] = f'{x["bawah"]:.2f} – {x["atas"]:.2f}' if x['bawah'] is not None else ''
                d[f'Kategori {x["tahun"]}'] = x['kategori']
            data.append(d)
        info = {
            'id_model': id_model, 'tahun_prediksi': tahun,
            'tgl_latih': row['tgl_latih'].strftime('%d %B %Y %H:%M') if row and row.get('tgl_latih') else '—',
            'metrik_horizon': (row or {}).get('metrik_horizon') or {},
        }
        return jsonify({'ok': True, 'data': data, 'info': info})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


def _filter_history_args():
    filter_wilayah  = request.args.get('filter_wilayah', '').strip()
    filter_kategori = request.args.get('filter_kategori', '').strip()
    search          = request.args.get('search', '').strip()
    where, params = ['w.is_deleted = 0'], []
    if filter_wilayah:
        where.append('hus.id_wilayah = %s'); params.append(filter_wilayah)
    if search:
        where.append('w.nama_wilayah LIKE %s'); params.append(f'%{search}%')
    outer, oparams = [], []
    if filter_kategori:
        outer.append('kategori_h3 = %s'); oparams.append(filter_kategori)
    return where, params, outer, oparams, filter_wilayah, filter_kategori, search


@app.route('/history')
def publik_history():
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        where, params, outer, oparams, filter_wilayah, filter_kategori, search = _filter_history_args()
        page     = max(1, request.args.get('page', 1, type=int))
        per_page = request.args.get('per_page', 10, type=int)
        per_page = per_page if per_page in (5, 10, 20, 50, 100) else 10
        _, total_rows = query_grup_simulasi(cur, where, params, outer, oparams, limit=1)
        total_pages = max(1, (total_rows + per_page - 1) // per_page)
        page = min(page, total_pages)
        riwayat, _ = query_grup_simulasi(cur, where, params, outer, oparams, limit=per_page,
                                         offset=(page - 1) * per_page)
        cur.execute("SELECT id_wilayah, nama_wilayah FROM wilayah WHERE is_deleted = 0 ORDER BY nama_wilayah")
        wilayah_list = cur.fetchall()
        cur.execute("SELECT DISTINCT kategori_ipm FROM hasil_uji_simulasi WHERE kategori_ipm IS NOT NULL")
        kategori_list = [r['kategori_ipm'] for r in cur.fetchall()]
        cur.close(); conn.close()
    except Exception as e:
        logger.error(f'publik_history error: {e}\n{traceback.format_exc()}')
        riwayat = []; wilayah_list = []; kategori_list = []
        total_rows = 0; total_pages = 1; page = 1; per_page = 10
        filter_wilayah = ''; filter_kategori = ''; search = ''

    return render_template('publik_history.html', riwayat=riwayat, wilayah_list=wilayah_list,
                           kategori_list=kategori_list, filter_wilayah=filter_wilayah,
                           filter_kategori=filter_kategori, search=search, total_rows=total_rows,
                           total_pages=total_pages, page=page, per_page=per_page,maks_pdf=MAKS_CETAK_PDF)


MAKS_CETAK_PDF = 10


def _ids_dari_query():
    ids = []
    for x in re.split(r'[,\s]+', request.args.get('ids', '')):
        if x.isdigit():
            ids.append(int(x))
    return list(dict.fromkeys(ids))


@app.route('/history/cetak')
def publik_history_cetak():
    """Pengembangan 3: cetak maks. 10 simulasi terpilih jadi satu PDF (satu infografis per halaman)."""
    ids = _ids_dari_query()
    if not ids:
        flash('Pilih minimal satu riwayat simulasi.', 'warning')
        return redirect(url_for('publik_history'))
    if len(ids) > MAKS_CETAK_PDF:
        return (f'Maksimal {MAKS_CETAK_PDF} simulasi per PDF. Gunakan ekspor Excel untuk data lebih banyak.', 400)
    conn = get_db(); cur = conn.cursor(dictionary=True)
    infos = [i for i in (susun_infografis(cur, x) for x in ids) if i]
    cur.close(); conn.close()
    if not infos:
        abort(404)
    is_publik = 'admin_id' not in session or request.args.get('from') == 'publik'
    return render_template('cetak_simulasi.html', infos=infos, is_publik=is_publik,
                           back_url=url_for('publik_history') if is_publik else url_for('riwayat_prediksi'))


@app.route('/api/publik/history/export')
def api_publik_history_export():
    """Pengembangan 3: ringkasan simulasi untuk Excel (tanpa profil daerah & foto).
    ?ids=1,2,3 → simulasi terpilih; tanpa ids → semua simulasi sesuai filter yang sedang aktif."""
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        ids = _ids_dari_query()
        if ids:
            ph = ','.join(['%s'] * len(ids))
            where = ['w.is_deleted = 0', f'hus.grup_simulasi IN (SELECT grup_simulasi FROM hasil_uji_simulasi '
                                         f'WHERE id_prediksi IN ({ph}))']
            rows, _ = query_grup_simulasi(cur, where, ids)
        else:
            where, params, outer, oparams, *_ = _filter_history_args()
            rows, _ = query_grup_simulasi(cur, where, params, outer, oparams)
        cur.close(); conn.close()

        data = []
        for i, r in enumerate(rows, 1):
            d = {'No': i, 'Tanggal Simulasi': r['tgl_simulasi'].strftime('%d/%m/%Y %H:%M') if r['tgl_simulasi'] else '',
                 'Kabupaten/Kota': r['nama_wilayah']}
            for h in (1, 2, 3):
                if r[f'tahun_h{h}']:
                    d[f'Tahun Prediksi {h}'] = r[f'tahun_h{h}']
                    d[f'IPM Prediksi {h}'] = round(r[f'ipm_h{h}'], 2) if r[f'ipm_h{h}'] is not None else None
                    d[f'Kategori {h}'] = r[f'kategori_h{h}']
            for j, s in enumerate(r['data_sequence'] or [], 1):
                d[f'Input {j} Tahun'] = s.get('tahun')
                d[f'Input {j} AHH'] = s.get('ahh')
                d[f'Input {j} HLS'] = s.get('hls')
                d[f'Input {j} RLS'] = s.get('rls')
                d[f'Input {j} Pengeluaran'] = s.get('pengeluaran')
                d[f'Input {j} IPM'] = s.get('ipm')
            data.append(d)
        return jsonify({'ok': True, 'data': data, 'total': len(data)})
    except Exception as e:
        logger.error(traceback.format_exc())
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/publik/indikator/<int:id_wilayah>')
def api_publik_indikator(id_wilayah):
    """Data historis satu wilayah (angka resmi) untuk isi otomatis form & chart."""
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("""
            SELECT tahun, COALESCE(ahh_sp2020, ahh) AS ahh, hls, rls, pengeluaran,
                   COALESCE(ipm_sp2020, ipm_aktual) AS ipm_aktual
            FROM indikator_historis WHERE id_wilayah = %s ORDER BY tahun ASC
        """, (id_wilayah,))
        rows = cur.fetchall(); cur.close(); conn.close()
        for r in rows:
            r['tahun'] = thn(r['tahun'])
        return jsonify({'ok': True, 'data': jsonable(rows)})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)}), 500


@app.route('/api/publik/simulasi', methods=['POST'])
def api_publik_simulasi():
    """
    Input 4 tahun × (AHH, HLS, RLS, Pengeluaran, IPM) dalam angka resmi BPS.
    AHH & IPM dikonversi ke basis lama (selisih basis per wilayah dari DB) sebelum masuk model.
    Output 3 tahun ke depan, disimpan sebagai 3 baris hasil_uji_simulasi dengan grup yang sama.
    """
    try:
        data = request.get_json(force=True)
        id_wilayah = int(data.get('id_wilayah', 0))
        sequence = data.get('sequence', [])
        W = ipm_model.WINDOW
        if not id_wilayah or not isinstance(sequence, list) or len(sequence) != W:
            return jsonify({'ok': False, 'msg': f'Data tidak lengkap. Diperlukan {W} tahun data.'}), 400

        seq = []
        for s in sequence:
            try:
                item = {'tahun': int(s.get('tahun')), 'ahh': float(s.get('ahh')), 'hls': float(s.get('hls')),
                        'rls': float(s.get('rls')), 'pengeluaran': float(s.get('pengeluaran')),
                        'ipm': float(s.get('ipm'))}
            except (TypeError, ValueError):
                return jsonify({'ok': False, 'msg': 'Semua indikator harus berupa angka.'}), 400
            err = _cek_rentang(item['ahh'], item['hls'], item['rls'], item['pengeluaran'], item['ipm'])
            if err:
                return jsonify({'ok': False, 'msg': f'Tahun {item["tahun"]}: {err}'}), 400
            seq.append(item)
        seq.sort(key=lambda x: x['tahun'])
        if any(b['tahun'] - a['tahun'] != 1 for a, b in zip(seq, seq[1:])):
            return jsonify({'ok': False, 'msg': 'Tahun input harus berurutan.'}), 400

        row_model, model = get_model_obj()

        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT nama_wilayah FROM wilayah WHERE id_wilayah = %s AND is_deleted = 0", (id_wilayah,))
        w = cur.fetchone()
        if not w:
            cur.close(); conn.close()
            return jsonify({'ok': False, 'msg': 'Wilayah tidak ditemukan.'}), 404
        nama = w['nama_wilayah']
        if nama not in model.region2id:
            cur.close(); conn.close()
            return jsonify({'ok': False, 'msg': f'Wilayah "{nama}" belum dikenal model aktif. '
                                                'Admin perlu melakukan retraining terlebih dahulu.'}), 400

        # selisih basis lama − SP2020 per tahun (AHH & IPM) untuk wilayah ini
        cur.execute("""SELECT tahun, ahh, ipm_aktual, ahh_sp2020, ipm_sp2020 FROM indikator_historis
                       WHERE id_wilayah = %s ORDER BY tahun""", (id_wilayah,))
        offset = {}
        for r in cur.fetchall():
            if None not in (r['ahh'], r['ahh_sp2020'], r['ipm_aktual'], r['ipm_sp2020']):
                offset[thn(r['tahun'])] = (float(r['ahh']) - float(r['ahh_sp2020']),
                                           float(r['ipm_aktual']) - float(r['ipm_sp2020']))

        def ke_lama(item):
            t = item['tahun']
            if t < ipm_model.TAHUN_SP2020:
                return item['ahh'], item['ipm']
            if t in offset:
                oa, oi = offset[t]
            elif offset:
                oa, oi = offset[min(offset, key=lambda x: abs(x - t))]
            else:
                oa = oi = 0.0
            return item['ahh'] + oa, item['ipm'] + oi

        window = []
        for item in seq:
            a, i = ke_lama(item)
            window.append([a, item['hls'], item['rls'], item['pengeluaran'], i])

        tahun_asal = seq[-1]['tahun']
        dasar = seq[-1]['ipm']
        hasil = model.forecast(nama, window, dasar, tahun_asal)
        mh = row_model.get('metrik_horizon') or {}
        params = get_klasifikasi_params()

        grup = str(uuid.uuid4())
        now = datetime.datetime.now()
        seq_json = json.dumps(seq)
        out, first_id = [], None
        for fc in hasil:
            h = fc['horizon']
            rm = (mh.get(str(h)) or {}).get('rmse') or 0
            nilai = round(fc['ipm_prediksi'], 4)
            kat = get_kategori_ipm(nilai, params)
            cur.execute("""
                INSERT INTO hasil_uji_simulasi (grup_simulasi, id_model, id_wilayah, data_sequence, tahun_prediksi,
                    horizon, nilai_prediksi, batas_bawah, batas_atas, kategori_ipm, tgl_simulasi)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """, (grup, row_model['id_model'], id_wilayah, seq_json, fc['tahun'], h, nilai,
                  round(nilai - rm, 4), round(nilai + rm, 4), kat, now))
            first_id = first_id or cur.lastrowid
            out.append({'horizon': h, 'tahun': fc['tahun'], 'nilai': round(nilai, 2), 'kategori': kat,
                        'bawah': round(nilai - rm, 2), 'atas': round(nilai + rm, 2)})
        conn.commit()

        cur.execute("""SELECT tahun, COALESCE(ipm_sp2020, ipm_aktual) AS ipm_aktual FROM indikator_historis
                       WHERE id_wilayah = %s ORDER BY tahun ASC""", (id_wilayah,))
        historis = [{'tahun': thn(r['tahun']), 'ipm_aktual': fnum(r['ipm_aktual'])} for r in cur.fetchall()]
        cur.close(); conn.close()

        return jsonify({'ok': True, 'id_prediksi': first_id, 'grup': grup, 'nama_wilayah': nama,
                        'tahun_asal': tahun_asal, 'ipm_dasar': dasar, 'prediksi': out,
                        'historis': historis, 'input': seq})
    except RuntimeError as e:
        return jsonify({'ok': False, 'msg': str(e)}), 503
    except Exception as e:
        logger.error(f'simulasi error: {traceback.format_exc()}')
        return jsonify({'ok': False, 'msg': f'Terjadi kesalahan: {str(e)}'}), 500


# ═══════════════════════════════════════════════════════════════════════════════
# ERROR HANDLERS
# ═══════════════════════════════════════════════════════════════════════════════

@app.errorhandler(404)
def not_found(e):
    if request.path.startswith('/api/'):
        return jsonify({'ok': False, 'msg': 'Endpoint tidak ditemukan.'}), 404
    return render_template('login.html'), 404


@app.errorhandler(500)
def internal_error(e):
    logger.error(f'Internal error: {e}')
    if request.path.startswith('/api/'):
        return jsonify({'ok': False, 'msg': 'Kesalahan server internal.'}), 500
    return render_template('login.html'), 500


def _pemanasan_model():
    """Muat TensorFlow & model aktif di background saat server start, supaya simulasi pertama tidak lambat."""
    try:
        import numpy as np
        _, model = get_model_obj()
        nama = next(iter(model.region2id))
        model.delta(nama, np.ones((ipm_model.WINDOW, len(ipm_model.FEATURES))) * model.scaler.data_min_)
        logger.info('Model aktif siap dipakai.')
    except Exception as e:
        logger.warning(f'Pemanasan model dilewati: {e}')


if __name__ == '__main__':
    threading.Thread(target=_pemanasan_model, daemon=True).start()
    # use_reloader=False: reloader Flask menjalankan dua proses → state retraining & cache model jadi ganda
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
