# Aplikasi Klasifikasi Penyakit Daun Tomat (Streamlit)

Aplikasi web interaktif untuk mendeteksi **10 kelas daun tomat** (9 penyakit/hama dan 1 sehat) berdasarkan model terbaik dari proyek penelitian: **EfficientNetB0 (Skenario 1 — data asli)** dengan akurasi uji **96,41%** (ROC-AUC **0,9973**, **4.842.413** parameter) pada dataset PlantVillage (20.999 citra).

## Fitur Utama
- **Unggah gambar** (`JPG` / `JPEG` / `PNG`), **ambil foto langsung dari kamera**, atau uji cepat dengan **contoh citra uji** di `sample_images/`.
- **Preprocessing identik dengan pelatihan**: konversi RGB (termasuk koreksi orientasi EXIF), resize bilinear ke `224×224`, dan skala piksel `float32` `[0, 255]` sesuai input `EfficientNetB0`.
- **Hasil prediksi lengkap**: nama penyakit (Bahasa Indonesia & label kelas dataset), persentase *confidence*, serta peringkat **Top-3 kelas** beserta probabilitasnya.
- **Informasi & penanganan penyakit** dalam Bahasa Indonesia untuk seluruh 10 kelas.
- **Peringatan otomatis** bila *confidence* rendah (`< 70%`), selisih Top-1 dan Top-2 tipis (`< 15%`), kualitas gambar terlalu gelap/polos/kecil, atau pasangan kelas rentan tertukar (*Late blight* vs *Leaf mold*).
- **Halaman Tentang** yang memuat judul penelitian, anggota tim, arsitektur model, dan ringkasan tabel perbandingan.

## Struktur Folder
```text
app/
├── app.py              # Aplikasi utama Streamlit (dengan header penelitian & tim)
├── model_utils.py      # Loader model (.keras / .weights.h5 / .tflite), preprocessing, & inferensi
├── disease_info.py     # Kamus deskripsi dan saran penanganan 10 kelas daun tomat
├── .streamlit/
│   └── config.toml     # Konfigurasi tema Light/Dark resmi aplikasi
├── requirements.txt    # Daftar dependensi untuk menjalankan & deploy aplikasi
├── README.md           # Panduan instalasi, ekspor model, dan deploy
├── models/             # Tempat menaruh model terlatih (efficientnetb0_S1.keras / .weights.h5 / .tflite)
└── sample_images/      # 5 contoh citra uji dari test set
```

## Cara Menyiapkan File Model Terlatih
Folder `models/` diisi dengan model terbaik hasil pelatihan di Kaggle (`train_all_models.ipynb`):

1. Jalankan `train_all_models.ipynb` di Kaggle (GPU T4 ×2, Internet On, **Save & Run All**), lalu unduh dari tab **Output** (`/kaggle/working/models/`).
2. Letakkan salah satu file model `EfficientNetB0` Skenario 1 (`efficientnetb0_S1.keras`, `efficientnetb0_S1.weights.h5`, atau `efficientnetb0_S1.tflite`) ke folder `app/models/`.
   - **Untuk deploy ke GitHub / Streamlit Cloud**, sisakan 1 file saja di `app/models/` (paling ringan `efficientnetb0_S1.tflite`, atau `efficientnetb0_S1.keras`).

*(Catatan: selama folder `app/models/` belum berisi model terlatih, aplikasi tetap berjalan dalam **Mode Verifikasi Antarmuka** dengan peringatan eksplisit).*

## Cara Instal & Menjalankan Secara Lokal

Disarankan menggunakan virtual environment dengan **Python 3.10 – 3.12**:

```bash
cd app
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan terbuka di browser pada alamat `http://localhost:8501`.

## Cara Deploy Gratis (Website Online)

### Opsi 1: Streamlit Community Cloud (Paling Mudah & Gratis)
1. Siapkan isi yang akan diunggah dari folder `app/` (`app.py`, `model_utils.py`, `disease_info.py`, `requirements.txt`, `.streamlit/config.toml`, `.gitignore`, `sample_images/`, dan folder `models/`).
2. Di dalam folder `models/`, cukup sertakan **1 file model saja**, yaitu **`efficientnetb0_S1.tflite`** (`18,33 MB` — jauh di bawah batas unggah web GitHub `25 MB` sehingga bisa langsung di-upload tanpa Git LFS dan sangat hemat RAM server).
3. Buat repositori baru di GitHub, unggah file-file tersebut ke root repositori.
4. Buka [share.streamlit.io](https://share.streamlit.io) → login dengan GitHub → klik **Create app** / **New app**.
5. Pilih repository dan branch → isi **Main file path** dengan `app.py` → di **Advanced settings** pilih **Python 3.11** → klik **Deploy**.

### Opsi 2: Hugging Face Spaces
1. Buka [huggingface.co/spaces](https://huggingface.co/spaces) → klik **Create new Space**.
2. Pilih **Space SDK: Streamlit** (atau Docker) dan visibilitas **Public**.
3. Unggah isi folder `app/` (`app.py`, `model_utils.py`, `disease_info.py`, `requirements.txt`, `.streamlit/config.toml`, `models/efficientnetb0_S1.tflite` atau `.keras`, dan `sample_images/`) ke root Space.
4. Space akan membangun container secara otomatis dan menyediakan URL publik untuk demo online.
