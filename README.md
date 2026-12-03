# Sistem Prediksi IPM Jawa Timur v2

Aplikasi web untuk memprediksi Indeks Pembangunan Manusia (IPM) 38 kabupaten/kota di Provinsi Jawa Timur hingga 3 tahun ke depan, menggunakan model **Bidirectional GRU (BiGRU) multi-horizon** berbasis *multivariate time series*. Sistem dilengkapi fitur simulasi publik, ekspor laporan, dan retraining model langsung dari web tanpa perlu kembali ke notebook.

Proyek ini merupakan bagian dari Tugas Akhir Program Studi S1 Informatika, Universitas Teknologi Yogyakarta.

![Halaman Home](screenshots/home.png)

## Fitur

**Halaman Publik**
- Riwayat data IPM dan indikator penyusunnya untuk 38 kabupaten/kota, dengan filter tahun dan pencarian wilayah
- Prediksi IPM 38 wilayah untuk 3 tahun ke depan (t+1, t+2, t+3) beserta rentang prediksi
- Simulasi prediksi: pengguna memasukkan data indikator 4 tahun, sistem menghasilkan prediksi 3 tahun
- Riwayat simulasi dengan ekspor multi-simulasi ke PDF (infografis A4) dan Excel
- Ekspor seluruh hasil prediksi ke Excel
- Halaman detail berupa infografis per wilayah

**Halaman Admin**
- Dashboard ringkasan model aktif dan metrik evaluasi per horizon
- Manajemen data indikator historis, termasuk tambah data tahun baru dan impor CSV
- Pengelolaan profil wilayah (deskripsi, logo, foto landmark)
- Retraining model secara real-time dengan visualisasi progres
- Konfigurasi parameter klasifikasi IPM

## Data

- Sumber: Badan Pusat Statistik (BPS) Provinsi Jawa Timur
- Cakupan: 38 kabupaten/kota di Jawa Timur, tahun 2010–2025
- Variabel: Angka Harapan Hidup (AHH), Harapan Lama Sekolah (HLS), Rata-rata Lama Sekolah (RLS), Pengeluaran per Kapita, dan IPM
- Penanganan perubahan metodologi: sejak 2020 BPS menggunakan basis Long Form SP2020 untuk AHH dan IPM. Model dilatih pada seri basis lama yang konsisten sepanjang 2010–2025, sedangkan tampilan dan hasil prediksi menggunakan angka resmi SP2020.

## Model

- Arsitektur: Bidirectional GRU dengan embedding wilayah
- Input: data indikator 4 tahun terakhir
- Output: prediksi IPM 1, 2, dan 3 tahun ke depan sekaligus
- Target: perubahan IPM tahunan (ΔIPM), dijumlahkan ke IPM tahun terakhir
- Validasi: *nested rolling-origin cross-validation* dengan tuning 30 kombinasi hyperparameter
- Rentang prediksi: ± RMSE per horizon

**Performa (rata-rata horizon 2–3 tahun)**

| Metrik | Nilai |
|---|---|
| MAPE | 0,60% |
| RMSE | 0,509 |
| MAE | 0,440 |

## Teknologi

- **Backend:** Python, Flask
- **Database:** MySQL
- **Machine Learning:** TensorFlow / Keras, scikit-learn, pandas, NumPy
- **Frontend:** HTML, CSS, JavaScript, Chart.js, SheetJS

## Struktur Folder

```
├── app.py                 # Aplikasi Flask (route publik & admin)
├── ipm_model.py           # Logika model: muat artefak, prediksi, retraining
├── ipm_jatim_v2.sql       # Struktur dan data database
├── requirements.txt       # Daftar library
├── model_store/           # Artefak model (model, scaler, metadata)
├── templates/             # Template HTML
├── static/                # CSS, JavaScript, gambar, logo wilayah
└── screenshots/           # Tangkapan layar aplikasi
```

## Instalasi

1. Clone repository

   ```
   git clone https://github.com/emalinda7/Prediksi_IPM_JawaTimur_v2.git
   cd Prediksi_IPM_JawaTimur_v2
   ```

2. Buat dan aktifkan virtual environment

   ```
   python -m venv venv
   venv\Scripts\activate
   ```

3. Install library

   ```
   pip install -r requirements.txt
   ```

4. Import database
   - Buat database `ipm_jatim_v2` di MySQL (misalnya lewat phpMyAdmin)
   - Import file `ipm_jatim_v2.sql`

5. Jalankan aplikasi

   ```
   python app.py
   ```

   Buka `http://localhost:5000` di browser.

Konfigurasi koneksi database dapat diatur melalui environment variable `DB_HOST`, `DB_USER`, `DB_PASS`, dan `DB_NAME`.

## Publikasi Terkait

[Evaluasi Bidirectional GRU untuk Prediksi Indeks Pembangunan Manusia Kabupaten/Kota Berbasis Multivariate Time Series](https://ejurnal.seminar-id.com/index.php/tin/article/view/11230). *Jurnal TIN: Terapan Informatika Nusantara*.

## Penulis

Syafiqka Emalinda Aflikha

S1 Informatika, Universitas Teknologi Yogyakarta
