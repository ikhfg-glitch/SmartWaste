# WasteVision - Web Klasifikasi Sampah

## Cara menjalankan

1. Install Python **3.9 sampai 3.12** di Windows. Python **3.11 direkomendasikan**.
2. Saat install Python, centang **Add Python to PATH**.
3. Ekstrak ZIP proyek ini.
4. Pastikan internet aktif dan ruang penyimpanan kosong mencukupi (dataset sekitar 656 MB, ditambah hasil ekstraksi dan library).
5. Klik dua kali `MULAI_WASTEVISION.bat`.
6. Tunggu instalasi library, download dataset, dan training selesai. Jangan tutup jendela terminal.
7. Buka `http://127.0.0.1:5000` di browser.

Pada pemakaian pertama, BAT memilih Python 3 yang tersedia (versi 3.9-3.12), membuat virtual environment, memasang library, mengunduh RealWaste dari UCI, melatih model, menyimpan `model_sampah.pkl`, lalu menjalankan Flask. Pada pemakaian selanjutnya, training dilewati jika file model sudah ada.

## Algoritma yang dipertahankan

- Fitur: Color Histogram (32 bin per channel) + HOG dari `fitur.py`.
- Klasifier: Voting Classifier dengan Random Forest, Gradient Boosting, dan SVM.
- Parameter Random Forest: 5 estimator.
- Parameter Gradient Boosting: 5 estimator, learning rate 0.1, max depth 1.
- Parameter SVM: RBF, C=1.0, probability=True.
- Soft voting untuk memperoleh probabilitas tiap kelas.
- Ensemble kedua: Gradient Boosting + Random Forest (soft voting), disimpan di `model_rf_gb.pkl`.
- Web menampilkan hasil ensemble 3 algoritma, lalu hasil ensemble 2 algoritma di bawahnya.

Parameter tersebut sama dengan `train_model.py` pada ZIP awal.

## Dataset

Dataset RealWaste berisi 4.752 gambar dalam 9 kategori dan dapat diunduh dari UCI Machine Learning Repository. Ukuran unduhan yang ditampilkan UCI sekitar 656.6 MB. Sumber dan sitasi: Single, S., Iranmanesh, S., & Raad, R. (2023). *RealWaste* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5SS4G. Lisensi yang dicantumkan UCI: CC BY 4.0.

## Struktur

```text
klasifikasi_sampah_web/
├── app.py
├── fitur.py
├── train_model.py
├── download_dataset.py
├── requirements.txt
├── MULAI_WASTEVISION.bat
├── model_sampah.pkl       # dibuat otomatis setelah training
├── dataset/               # diunduh dan diekstrak otomatis
├── templates/
│   └── index.html
└── static/
    └── css/
        └── style.css
```

## Catatan

- HTML dan CSS terpisah; tidak menggunakan JavaScript.
- Prediksi dan persentase merupakan probabilitas keluaran model, bukan pengukuran komposisi fisik sampah.
- Training HOG + SVM pada ribuan gambar dapat memakan waktu dan RAM/CPU cukup besar.
- Jika `model_sampah.pkl` dan `model_rf_gb.pkl` sudah ada, BAT tidak melatih ulang. Hapus keduanya jika ingin training ulang.
- Untuk hosting nanti, konfigurasi server produksi perlu disesuaikan dengan platform hosting.
