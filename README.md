# UAS Data Mining (SIF304) — Klasifikasi Diabetes & Clustering Lokasi Gerai Kopi

## NAMA dan NIM
> **Nama :** _(isi nama Anda)_
> **NIM  :** _(isi NIM Anda)_
> **Mata Kuliah :** Data Mining (SIF304) — Genap 2025/2026
> **Dosen Pengampu :** Teuku Rizky Noviandy, S.Kom., M.Kom.

---

## Penjelasan Proyek

Proyek ini merupakan implementasi **Supervised Learning** dan **Unsupervised
Learning** dalam satu aplikasi web berbasis **Streamlit**, terdiri dari dua
bagian:

### A. Klasifikasi Risiko Diabetes (Supervised Learning)
Menggunakan dataset **Pima Indians Diabetes Database** untuk memprediksi
apakah seorang pasien berisiko mengidap diabetes berdasarkan fitur-fitur
klinis (jumlah kehamilan, kadar glukosa, tekanan darah, ketebalan kulit,
insulin, BMI, riwayat keturunan diabetes, dan usia).

Tiga algoritma klasifikasi dibangun dan dibandingkan:
- **K-Nearest Neighbors (KNN)**
- **Naive Bayes (Gaussian)**
- **Decision Tree**

Setiap model dievaluasi menggunakan metrik **akurasi, precision, recall,
F1-score**, serta divisualisasikan dalam bentuk **confusion matrix**.
Nilai `0` pada kolom yang secara medis tidak mungkin bernilai nol (Glucose,
BloodPressure, SkinThickness, Insulin, BMI) diperlakukan sebagai data hilang
dan diimputasi menggunakan median per kelas `Outcome`.

### B. Clustering Lokasi Gerai Kopi & Deteksi Zona Sepi (Unsupervised Learning)
Menggunakan dataset lokasi gerai kopi (koordinat `x, y`, kepadatan
penduduk, arus lalu lintas, jumlah kompetitor, dan status area komersial)
untuk mengelompokkan lokasi menggunakan **K-Means Clustering**.

Setiap klaster diberi skor potensi pelanggan berdasarkan kombinasi kepadatan
penduduk dan arus lalu lintas. Klaster dengan skor terendah ditandai sebagai
**"Zona Sepi"** (potensi pelanggan rendah), sedangkan klaster dengan skor
tertinggi ditandai sebagai **"Zona Ramai"**. Hasil klaster divisualisasikan
dalam scatter plot berbasis koordinat lokasi, dan pengguna dapat memasukkan
data lokasi baru untuk memprediksi termasuk zona apa lokasi tersebut.

---

## Struktur Proyek

```
├── app.py                          # Aplikasi utama Streamlit (multi-halaman)
├── utils_diabetes.py                # Modul preprocessing & training klasifikasi
├── utils_kopi.py                    # Modul preprocessing & training clustering
├── requirements.txt                 # Daftar dependensi Python
├── data/
│   ├── diabetes.csv                 # Dataset Pima Indians Diabetes
│   └── lokasi_gerai_kopi_clean.csv  # Dataset lokasi gerai kopi
├── laporan/
│   └── Laporan_UAS_DataMining.pdf   # Laporan proyek (format PDF)
└── README.md
```

---

## Instruksi Menjalankan Aplikasi

### 1. Menjalankan secara lokal

```bash
# 1. Clone repository
git clone https://github.com/USERNAME/uas-data-mining-sif304.git
cd uas-data-mining-sif304

# 2. (Opsional tapi disarankan) buat virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependensi
pip install -r requirements.txt

# 4. Jalankan aplikasi
streamlit run app.py
```

Aplikasi akan terbuka otomatis di browser pada `http://localhost:8501`.

### 2. Deploy ke Streamlit Cloud

1. Push seluruh folder proyek ini ke repository **GitHub** (publik).
2. Buka [https://streamlit.io/cloud](https://streamlit.io/cloud) dan login
   menggunakan akun GitHub.
3. Klik **"New app"**, pilih repository dan branch yang berisi proyek ini.
4. Isi **Main file path** dengan `app.py`.
5. Klik **Deploy**. Tunggu proses build selesai (Streamlit Cloud akan
   otomatis membaca `requirements.txt`).
6. Setelah aktif, salin URL aplikasi dan tempelkan pada bagian **Link
   aplikasi Streamlit yang aktif** di bawah ini.

---

## Link Aplikasi Streamlit yang Aktif
> _(isi dengan URL Streamlit Cloud setelah proses deploy, contoh:
> `https://uas-data-mining-sif304.streamlit.app`)_

## Link GitHub Repository
> _(isi dengan URL repository GitHub Anda setelah di-push)_

---

## Sumber Dataset
- Dataset Diabetes: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
- Dataset Gerai Kopi: disediakan oleh dosen pengampu (lihat soal UAS)

## Teknologi yang Digunakan
- Python 3.10+
- Streamlit
- scikit-learn
- pandas, numpy
- matplotlib, seaborn
