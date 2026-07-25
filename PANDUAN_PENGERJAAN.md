# Panduan Langkah-Langkah Pengerjaan UAS

Dokumen ini menjelaskan langkah-langkah yang dilakukan dalam mengerjakan
proyek ini dari awal sampai selesai, sekaligus panduan agar Anda bisa
menjalankan dan menyelesaikan submission dengan benar.

## 1. Memahami Soal dan Menyiapkan Dataset
- Soal terdiri dari 2 bagian: (A) Klasifikasi diabetes, (B) Clustering lokasi gerai kopi.
- Dataset diabetes (`diabetes.csv`) diambil dari arsip yang Anda unggah (`archive__1_.zip`).
- Dataset gerai kopi (`lokasi_gerai_kopi_clean.csv`) yang Anda unggah sudah bersih
  (tidak ada nilai kosong) dan berisi 5.000 baris dengan kolom `x, y,
  population_density, traffic_flow, competitor_count, is_commercial`.

## 2. Eksplorasi & Pembersihan Data (EDA)
- Dataset diabetes diperiksa: ditemukan nilai `0` yang tidak masuk akal secara
  medis pada kolom Glucose, BloodPressure, SkinThickness, Insulin, dan BMI.
- Nilai-nilai tersebut ditangani dengan **imputasi median per kelas Outcome**
  (lihat `utils_diabetes.py -> load_and_clean_data()`).

## 3. Membangun Model Klasifikasi (Bagian A)
- Data dibagi 80% latih / 20% uji secara *stratified*, lalu dinormalisasi
  dengan `StandardScaler`.
- Tiga model dilatih: `KNeighborsClassifier`, `GaussianNB`,
  `DecisionTreeClassifier` (lihat `utils_diabetes.py -> train_all_models()`).
- Evaluasi dihitung: akurasi, precision, recall, F1-score, dan confusion
  matrix (`evaluate_all_models()`).

## 4. Membangun Model Clustering (Bagian B)
- Fitur `population_density, traffic_flow, competitor_count, is_commercial`
  dinormalisasi dengan `StandardScaler`.
- Jumlah klaster optimal (k) ditentukan melalui **Elbow Method** dan
  **Silhouette Score** (`utils_kopi.py -> find_best_k()`); dipilih k = 4.
- Model `KMeans` dilatih, lalu setiap klaster diberi **skor potensi
  pelanggan** berdasarkan kombinasi kepadatan penduduk & arus lalu lintas.
  Klaster dengan skor terendah ditandai sebagai **Zona Sepi**
  (`utils_kopi.py -> summarize_clusters()`).

## 5. Membangun Aplikasi Streamlit
- `app.py` menggabungkan kedua bagian dalam satu aplikasi multi-halaman
  (navigasi di sidebar): Beranda, Klasifikasi Diabetes, Clustering Gerai Kopi.
- Setiap halaman berisi visualisasi, tabel evaluasi/ringkasan, serta form
  input interaktif untuk prediksi data baru.
- Model dilatih otomatis saat aplikasi pertama kali dijalankan dan disimpan
  di cache (`@st.cache_resource`) agar tidak perlu dilatih ulang setiap
  interaksi pengguna.

## 6. Menjalankan Aplikasi Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 7. Meng-upload Proyek ke GitHub
1. Buat repository baru di GitHub (misal: `uas-data-mining-sif304`).
2. Di folder proyek ini, jalankan:
   ```bash
   git init
   git add .
   git commit -m "Initial commit - UAS Data Mining SIF304"
   git branch -M main
   git remote add origin https://github.com/USERNAME/uas-data-mining-sif304.git
   git push -u origin main
   ```

## 8. Deploy ke Streamlit Cloud
1. Buka https://streamlit.io/cloud lalu login dengan akun GitHub.
2. Klik **New app**, pilih repository yang baru saja di-push.
3. Isi **Main file path**: `app.py`.
4. Klik **Deploy** dan tunggu proses build selesai.
5. Salin URL yang dihasilkan (contoh: `https://uas-data-mining-sif304.streamlit.app`).

## 9. Melengkapi README.md dan Laporan
- Isi bagian **NAMA dan NIM** di `README.md`.
- Isi bagian **Link aplikasi Streamlit yang aktif** dan **Link GitHub
  Repository** di `README.md` setelah langkah 7 & 8 selesai.
- Buka `laporan/Laporan_UAS_DataMining.docx`, lengkapi Nama & NIM pada
  halaman judul, lalu export ulang ke PDF (File > Save As > PDF) jika ada
  perubahan. File `laporan/Laporan_UAS_DataMining.pdf` sudah tersedia
  sebagai draf awal.

## 10. Submission Akhir
Kumpulkan sesuai instruksi soal:
- Laporan dalam bentuk PDF → `laporan/Laporan_UAS_DataMining.pdf`
- Link GitHub Repository
- (Link aplikasi Streamlit aktif dicantumkan di README & laporan)
