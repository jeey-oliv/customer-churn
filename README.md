<div align="center">

# 📡 Churn Kitty Telco: Customer Churn Prediction Dashboard 🐱

**Dashboard interaktif bertema platformer 8-bit untuk memprediksi & menyegmentasi pelanggan telekomunikasi yang berisiko berhenti berlangganan (churn)**

![Python](https://img.shields.io/badge/Python-3.10%2B-A8D8F0?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-F7B8D0?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-4A90C8?style=for-the-badge&logo=scikitlearn&logoColor=white)
![kmodes](https://img.shields.io/badge/kmodes-Clustering-EE94B8?style=for-the-badge)
![Plotly](https://img.shields.io/badge/Plotly-Charts-6FB3DE?style=for-the-badge&logo=plotly&logoColor=white)

🐾 [Demo Aplikasi](#) · 📓 [Notebook](#) · 📦 [Dataset Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

</div>

---

## 📑 Daftar Isi
- [Latar Belakang](#-latar-belakang)
- [Fitur Dashboard](#-fitur-dashboard)
- [Dataset](#-dataset)
- [Alur Machine Learning](#️-alur-machine-learning)
- [Hasil Model](#-hasil-model)
- [Segmentasi Pelanggan (Clustering)](#-segmentasi-pelanggan-clustering)
- [Insight & Rekomendasi](#-insight--rekomendasi)
- [Struktur Repository](#-struktur-repository)
- [Cara Menjalankan](#-cara-menjalankan)
- [Deploy ke Streamlit Cloud](#️-deploy-ke-streamlit-community-cloud)
- [Format CSV Prediksi Massal](#-format-csv-untuk-prediksi-massal)
- [Kustomisasi Tema](#-kustomisasi-tema)
- [Troubleshooting](#-troubleshooting)

---

## 💡 Latar Belakang

*Customer churn* (pelanggan berhenti berlangganan) adalah salah satu masalah terbesar di industri telekomunikasi. Mendapatkan pelanggan baru jauh lebih mahal daripada mempertahankan pelanggan lama. Karena itu, mengenali pelanggan yang berisiko churn **sebelum** mereka pergi sangat berharga bagi bisnis.

Proyek ini membangun **pipeline machine learning end-to-end**, mulai dari cleaning, EDA, preprocessing, cross-validation, tuning, evaluasi, hingga **segmentasi pelanggan dengan clustering**. Hasilnya disajikan sebagai **dashboard Streamlit** yang bisa dipakai siapa saja lewat browser.

- **Jenis masalah:** klasifikasi biner (Churn = Yes / No)
- **Tantangan:** data tidak seimbang (±73% bertahan, ±27% churn), sehingga evaluasi memakai **F1-score** dan **ROC-AUC**, bukan hanya akurasi.

---

## ✨ Fitur Dashboard

Dashboard terdiri dari **8 tab** dan **sidebar pengaturan**:

| Tab | Isi |
|---|---|
| 🏠 **Beranda** | Ringkasan KPI (total pelanggan, churn, rata-rata tenure, biaya, pendapatan hilang), donut komposisi pelanggan, churn per kontrak, fakta menarik, dan tabel dataset dengan filter + unduh |
| 📊 **Eksplorasi Data** | Histogram & boxplot fitur numerik, churn rate per fitur kategorikal, tren churn per kelompok tenure, pengaruh jumlah add-on, heatmap korelasi, scatter tenure vs biaya, statistik deskriptif, dan kualitas data |
| 🔮 **Prediksi Pelanggan** | Form input satu pelanggan → gauge probabilitas churn, tingkat risiko, **perbandingan 3 model**, **faktor penentu prediksi**, saran retensi, dan unduh hasil |
| 📂 **Prediksi Massal** | Upload CSV (atau pakai data contoh) → ringkasan, sebaran risiko, distribusi probabilitas, 10 pelanggan paling berisiko, filter, unduh hasil; akurasi dihitung otomatis jika file berisi kolom `Churn` |
| 🧪 **Performa Model** | Tabel & grafik metrik 3 model, ROC curve, confusion matrix interaktif, analisis pengaruh threshold, dan hasil cross-validation dari notebook |
| 💡 **Insight & Rekomendasi** | Feature importance (koefisien LR / importance RF & GB), insight utama berbasis data, dan rekomendasi bisnis |
| 🧩 **Segmentasi Pelanggan** | Clustering dengan **K-Means, K-Medoids, K-Modes, K-Prototypes**: kartu segmen ber-persona, peta PCA 2D, churn rate per segmen, sidik jari segmen (heatmap z-score), box plot, komposisi atribut, profil lengkap, medoid/modus, Elbow & silhouette, perbandingan 4 algoritma, unduh hasil |
| 📖 **Tentang** | Deskripsi proyek, alur pipeline, dan kamus data |

**Sidebar:**
- 🤖 Pilih model untuk prediksi (Logistic Regression / Random Forest / Gradient Boosting)
- 🎚️ Atur **ambang batas (threshold)** churn; semua prediksi & confusion matrix ikut berubah
- 📦 Info singkat dataset

**Tampilan:** tema **platformer 8-bit orisinal** dengan langit biru pastel, awan & bukit pixel, dan sedikit aksen pink. Elemen telekomunikasi berupa pixel art: menara sinyal dengan gelombang berkedip, bar sinyal, amplop pesan yang terbang, dan telepon retro yang berdering. Jagoannya kucing pixel kecil ber-headset yang berjalan menuju menara sinyal 🐱📞. Semua sprite digambar sendiri dari grid pixel di dalam `app.py`. Font: Pixelify Sans (judul) + Quicksand (teks).

---

## 📦 Dataset

**Telco Customer Churn** dari [Kaggle (blastchar)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), dataset sampel IBM: **7.043 pelanggan × 21 kolom**.

| Kelompok | Kolom |
|---|---|
| 👤 Demografi | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| 📶 Layanan | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| 🧾 Akun | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| 🎯 Target | `Churn` (Yes / No) |

Catatan kualitas data: `TotalCharges` tersimpan sebagai teks dan memiliki **11 nilai kosong** (pelanggan dengan tenure 0), lalu diisi median di dalam pipeline.

---

## 🛤️ Alur Machine Learning

```
Load data ─► Cleaning ─► EDA ─► Train/Test split (80:20, stratified)
     ─► Preprocessing pipeline ─► 5-Fold Cross-Validation (3 model)
     ─► GridSearchCV (tuning) ─► Evaluasi test set ─► Insight
```

| Tahap | Detail |
|---|---|
| Cleaning | `TotalCharges` → numerik, hapus `customerID`, `Churn` → 1/0 |
| Fitur numerik | `SimpleImputer(median)` → `StandardScaler` |
| Fitur kategorikal | `SimpleImputer(most_frequent)` → `OneHotEncoder(drop="if_binary")` |
| Model dibandingkan | Logistic Regression, Random Forest, Gradient Boosting |
| Penanganan imbalance | `class_weight="balanced"` |
| Tuning | `GridSearchCV` pada `C` ∈ {0.01, 0.1, 1, 10}, scoring ROC-AUC → **C = 10** |

Seluruh preprocessing ada di dalam `Pipeline`, jadi tidak ada *data leakage*.

---

## 🏅 Hasil Model

**5-Fold Cross-Validation (data training):**

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Gradient Boosting | 0.8033 | 0.5902 | **0.8478** |
| **Logistic Regression** | 0.7488 | **0.6286** | 0.8459 |
| Random Forest | 0.7888 | 0.5439 | 0.8247 |

**Model final, Logistic Regression (C=10), pada test set:**

| Metrik | Skor |
|---|---|
| Accuracy | 0.7402 |
| F1-score | 0.6155 |
| ROC-AUC | 0.8406 |
| Recall (Churn) | 0.78 |

🎀 **Kenapa Logistic Regression?** ROC-AUC-nya hampir setara dengan Gradient Boosting, tapi **F1 dan recall lebih tinggi** (lebih banyak pelanggan churn yang tertangkap), **mudah diinterpretasi** lewat koefisien, dan **ringan** dijalankan.

---

## 🧩 Segmentasi Pelanggan (Clustering)

Clustering dipakai untuk **mengelompokkan pelanggan** yang profilnya mirip (unsupervised). Kolom `Churn` **tidak ikut** membentuk cluster, dan hanya dipakai setelahnya untuk membaca risiko tiap segmen.

| Algoritma | Input | Pusat cluster | Jarak | Implementasi |
|---|---|---|---|---|
| **K-Means** | numerik terstandardisasi + one-hot | rata-rata (centroid) | Euclidean | `sklearn.cluster.KMeans` |
| **K-Medoids** | numerik terstandardisasi + one-hot | pelanggan asli (medoid) | Euclidean | NumPy (alternating + init k-medoids++) |
| **K-Modes** | kategorikal (tenure & tagihan di-bin) | modus | jumlah ketidakcocokan | `kmodes.KModes` (init Huang) |
| **K-Prototypes** | numerik + kategorikal | centroid + modus | Euclidean + γ × ketidakcocokan | `kmodes.KPrototypes` (init Cao) |

**Pengaturan:** algoritma, jumlah cluster `k` (2–8), atribut kategorikal, jumlah sampel (K-Medoids maks. 3.000 karena menghitung matriks jarak penuh), dan seed.

**Persona segmen otomatis:** 📵 *Rawan Putus* (churn tertinggi), 📞 *Pelanggan Setia* (churn terendah), dan di antaranya 💎 *Pengguna Premium* / 📶 *Pengguna Hemat* berdasarkan tagihan bulanan.

**Evaluasi:**
- **Silhouette score**: dihitung di ruang yang sama untuk keempat algoritma (numerik + one-hot) agar adil.
- **Cost**: fungsi objektif masing-masing algoritma.
- **Elbow & silhouette** untuk k = 2–8.
- **Perbandingan 4 algoritma**: silhouette, *selisih churn antar segmen*, ukuran segmen terkecil, dan waktu proses.

> K-Medoids ditulis sendiri dengan NumPy karena `scikit-learn-extra` belum menyediakan versi siap pakai untuk Python terbaru dan sering gagal di-install di Streamlit Cloud.

---

## 🔍 Insight & Rekomendasi

**Faktor pendorong churn:**
1. 📝 Kontrak **month-to-month**
2. ⏳ **Tenure pendek** (pelanggan baru)
3. 📶 Internet **Fiber optic**
4. 💳 Pembayaran **Electronic check**
5. 🛠️ **Tidak** berlangganan Tech Support / Online Security

**Rekomendasi bisnis:**
- 🎁 Beri diskon untuk pelanggan bulanan yang pindah ke kontrak 1–2 tahun
- 🌱 Program onboarding & loyalitas untuk 6–12 bulan pertama
- 🛠️ Bundling add-on Tech Support + Online Security
- 💳 Insentif untuk beralih ke pembayaran otomatis
- 📶 Evaluasi harga & kualitas layanan fiber optic

---

## 📁 Struktur Repository

```
📦 telco-churn-dashboard
├── app.py                                 # kode utama dashboard Streamlit
├── requirements.txt                       # daftar library Python
├── README.md                              # dokumentasi proyek
├── WA_Fn-UseC_-Telco-Customer-Churn.csv   # dataset (wajib)
├── telco_churn_model.pkl                  # model dari notebook (opsional)
├── notebook.ipynb                         # notebook eksperimen (opsional)
└── .streamlit/
    └── config.toml                        # warna dasar biru pastel
```

> 🐱 **Tentang model:** jika `telco_churn_model.pkl` ada dan cocok dengan versi scikit-learn, file itu dipakai sebagai Logistic Regression. Jika tidak ada, **semua model dilatih otomatis dari CSV** saat aplikasi pertama kali dibuka (beberapa detik), lalu disimpan di cache.

---

## 🚀 Cara Menjalankan

**1. Clone repository**
```bash
git clone https://github.com/<username>/<nama-repo>.git
cd <nama-repo>
```

**2. (Opsional) Buat virtual environment**
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

**3. Install library**
```bash
pip install -r requirements.txt
```

**4. Jalankan dashboard**
```bash
streamlit run app.py
```
Buka `http://localhost:8501` di browser 📡

---

## ☁️ Deploy ke Streamlit Community Cloud

1. Pastikan semua file di atas (termasuk dataset CSV dan folder `.streamlit`) sudah di-push ke GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io) lalu login dengan akun GitHub.
3. Klik **Create app** → **Deploy a public app from GitHub**.
4. Isi:
   - **Repository:** `<username>/<nama-repo>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Klik **Deploy** dan tunggu beberapa menit sampai library selesai di-install.
6. Salin link aplikasi dan tempel di bagian **Demo Aplikasi** di atas 🐾

---

## 📄 Format CSV untuk Prediksi Massal

File CSV harus memiliki 19 kolom fitur berikut (nama harus sama persis):

```
gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines,
InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport,
StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod,
MonthlyCharges, TotalCharges
```

- Kolom `customerID` boleh ada (ikut ditampilkan di hasil).
- Kolom `Churn` boleh ada; jika ada, dashboard menghitung akurasi prediksi otomatis.
- Template CSV bisa diunduh langsung dari tab **📂 Prediksi Massal**.

---

## 🎨 Kustomisasi Tema

- **Warna dasar** (tombol, slider, latar, teks) diatur di `.streamlit/config.toml`.
- **Warna grafik & kartu** diatur di bagian atas `app.py` (variabel `NAVY`, `BLUE`, `BLUE_DARK`, `SKY`, `PINK`, dan seterusnya).
- **Sprite pixel** (kucing, menara, telepon, amplop, awan) berupa grid karakter (`CAT_GRID`, `TOWER_GRID`, `PHONE_GRID`, ...). Ubah karakter di grid untuk mengubah gambarnya, dan ubah warna lewat `PIX_COLORS`.
- **Latar awan & bukit** dibuat oleh fungsi `_bg_svg()` dan `_hills_svg()`, sedangkan animasi ada di blok `CUSTOM_CSS`.

---

## 🛠️ Troubleshooting

| Masalah | Solusi |
|---|---|
| `Model belum bisa disiapkan` | Pastikan `WA_Fn-UseC_-Telco-Customer-Churn.csv` ada di folder yang sama dengan `app.py` |
| `ModuleNotFoundError` | Jalankan `pip install -r requirements.txt` |
| Error saat memuat `.pkl` | Tidak masalah, model otomatis dilatih ulang dari CSV. Bisa juga hapus file `.pkl` dari repo |
| Tema warna tidak berubah | Pastikan nama folder `.streamlit` (diawali titik) dan berada sejajar dengan `app.py` |
| `Kolom belum ada` saat upload CSV | Cocokkan nama kolom dengan format di atas atau gunakan template |
| Tab Segmentasi terasa lambat | K-Prototypes & tombol Elbow paling berat, jadi kecilkan jumlah sampel. Hasil yang sama disimpan di cache |
| Font pixel tidak muncul | Font dimuat dari Google Fonts, jadi pastikan perangkat terhubung internet |

---

## 🧰 Teknologi

Python · Streamlit · pandas · NumPy · scikit-learn · kmodes · Plotly · joblib

---

<div align="center">

Dibuat dengan 💙 dan sedikit bantuan kucing ber-headset 🐱📞📡

</div>
