# DL-Regresi_Burn_Rate

Prediksi **Burn Rate** karyawan (regresi, skala 0–1) menggunakan **Multilayer Perceptron (MLP)** dan pembandingan dengan baseline **Decision Tree Regressor**.

Proyek mata kuliah **Deep Learning (INFO-4749)**, Program Studi Informatika, Fakultas Ilmu Komputer, Universitas Bhayangkara Jakarta Raya — Evaluasi Akhir Semester Ganjil 2026/2027. Dosen: Dr. Mukhlis, S.Kom., MT.

**Penulis:** Raihan Ariq Muzakki (NIM 202310715297)

---

## Ringkasan

| | |
|---|---|
| Tugas | Regresi tabular: memprediksi `Burn Rate` (0–1) |
| Dataset | HackerEarth Employee Burnout Challenge (Kaggle) |
| Model utama | MLP 9–64–32–1 (ReLU, output linear, 2.753 parameter) |
| Baseline | Decision Tree Regressor (`max_depth=5`, `min_samples_split=10`, `min_samples_leaf=5`) |
| Metrik | MAE, RMSE, R² |
| Kerangka kerja | CRISP-DM |
| Lingkungan | Google Colab (TensorFlow/Keras, scikit-learn) |

## Dataset

- Sumber: <https://www.kaggle.com/datasets/redwankarimsony/hackerearth-employee-burnout-challenge>
- `train.csv`: 22.750 baris; 1.124 baris tanpa target dikeluarkan sehingga **21.626 baris berlabel** dipakai.
- `test.csv`: 12.250 baris **tanpa label** (hanya dipakai untuk inferensi).
- Fitur yang dipakai (6): `Gender`, `Company Type`, `WFH Setup Available`, `Designation`, `Resource Allocation`, `Mental Fatigue Score` (menjadi 9 fitur setelah one-hot encoding). `Employee ID` dan `Date of Joining` tidak dipakai.
- Target: `Burn Rate`.

> Berkas data **tidak disertakan** di repositori ini. Unduh dari halaman Kaggle di atas. Halaman dataset mencantumkan lisensi LGPL-3.0, yang pada dasarnya ditujukan untuk perangkat lunak; gunakan data untuk keperluan akademik dengan mencantumkan sumber.

## Metodologi singkat

1. **Pembagian data:** 70% training (15.138), 15% validation (3.244), 15% testing (3.244), `random_state=42`.
2. **Preprocessing** (Pipeline + ColumnTransformer, di-*fit* hanya pada data training untuk mencegah data leakage): imputasi median untuk fitur numerik, one-hot encoding untuk fitur kategorikal, `StandardScaler` khusus MLP.
3. **MLP:** loss MSE, optimizer Adam (learning rate 0,001), batch size 32.
4. **Eksperimen MLP:**
   - **E1** — model awal, 50 epoch
   - **E2** — E1 + early stopping (patience 10, restore best weights)
   - **E3** — E2 + regularisasi L2 (λ = 0,001)
5. **Pemilihan model** berdasarkan RMSE validation terendah; data testing dipakai sekali untuk evaluasi akhir.

## Hasil

**Validation**

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Decision Tree | 0,05446 | 0,07030 | 0,87461 |
| MLP E1 (terpilih) | 0,04888 | 0,06301 | 0,89927 |
| MLP E2 | 0,04922 | 0,06331 | 0,89831 |
| MLP E3 | 0,05023 | 0,06514 | 0,89236 |

**Testing (3.244 sampel)**

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Decision Tree | 0,05337 | 0,06839 | 0,87680 |
| **MLP E1** | **0,04706** | **0,06055** | **0,90343** |

MLP E1 menurunkan RMSE sekitar 11,46% dan MAE sekitar 11,8% dibandingkan Decision Tree. Early stopping dan regularisasi L2 tidak memperbaiki kinerja validation pada konfigurasi ini. Kesalahan terbesar terjadi pada Burn Rate tinggi (di atas 0,75).

Inferensi pada `test.csv` menghasilkan 12.250 prediksi (rentang 0,0051–0,9629).

## Catatan dan keterbatasan

- Hasil berasal dari **satu pembagian data dan satu seed**; tidak ada uji signifikansi atau pengulangan multi-seed.
- `Mental Fatigue Score` berkorelasi sangat kuat dengan target (r = 0,94455), sehingga model sangat bergantung pada satu fitur dominan. Korelasi tidak membuktikan kausalitas.
- Dokumentasi dataset tidak menjelaskan cara target dibentuk, sehingga hasil tidak dapat digeneralisasi ke populasi pekerja tertentu.
- **Model belum di-deploy.** Proyek berhenti pada evaluasi dan inferensi batch di notebook.
- Hasil pelatihan jaringan saraf dapat sedikit berbeda antar-lingkungan atau versi pustaka.

## Cara menjalankan

1. Unduh `train.csv` dan `test.csv` dari Kaggle.
2. Buka `DL_Regresi_Burn_Rate.ipynb` di Google Colab (GPU opsional; model ringan dan dapat berjalan di CPU).
3. Sesuaikan jalur berkas data pada sel pemuatan data. Pada notebook, data dibaca dari Google Drive (`/content/drive/MyDrive/DEEP LEARNING/`); ubah bila lokasi berbeda.
4. Jalankan semua sel secara berurutan (*Runtime → Run all*).

### Dependensi

Versi pada runtime Colab yang digunakan:

| Komponen | Versi |
|---|---|
| Python | 3.13.16 |
| TensorFlow / Keras | 2.21.0 / 3.13.2 |
| scikit-learn | 1.6.1 |
| NumPy | 2.4.6 |
| pandas | 2.2.3 |
| Matplotlib / Seaborn | 3.10.0 / 0.13.2 |
| joblib | 1.6.0 |

Instalasi lokal (versi mengikuti ketersediaan paket di lingkungan Anda):

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn joblib
```

## Struktur repositori

```
.
├── DL_Regresi_Burn_Rate.ipynb   # notebook utama: EDA, preprocessing, pemodelan, evaluasi, inferensi
└── README.md
```

## Sumber

- HackerEarth Employee Burnout Challenge. Kaggle. <https://www.kaggle.com/datasets/redwankarimsony/hackerearth-employee-burnout-challenge>
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*. <https://arxiv.org/abs/1412.6980>
- Wirth, R., & Hipp, J. (2000). CRISP-DM: Towards a standard process model for data mining.

## Penggunaan alat bantu

Asisten AI generatif (Claude, Anthropic) digunakan sebagai alat bantu penyusunan dokumentasi. Angka performa bersumber dari keluaran notebook dan berkas hasil evaluasi proyek.
