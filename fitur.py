# fitur.py
# Fungsi ekstraksi fitur. File ini dipakai bersama oleh train_model.py dan app.py
# supaya fitur saat training dan saat prediksi PERSIS sama.
import cv2
import numpy as np
from skimage.feature import hog

# pengaturan ini sama dengan yang ada di notebook
BINS = 32
UKURAN_HOG = (128, 128)
ORIENTASI = 9
PIXEL_PER_CELL = (8, 8)
CELL_PER_BLOCK = (2, 2)


def ekstrak_warna(img):
    # img dibaca cv2 (BGR), diubah ke RGB lalu dihitung histogram tiap channel
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    hasil = []
    for ch in range(3):
        hist = cv2.calcHist([img], [ch], None, [BINS], [0, 256])
        hist = hist.flatten()
        hist = hist / hist.sum()
        hasil.extend(hist)

    return np.array(hasil, dtype=np.float32)


def ekstrak_hog(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, UKURAN_HOG)

    fitur = hog(gray,
                orientations=ORIENTASI,
                pixels_per_cell=PIXEL_PER_CELL,
                cells_per_block=CELL_PER_BLOCK,
                block_norm="L2-Hys")

    return fitur.astype(np.float32)


def ekstrak_fitur(img):
    # urutan harus warna dulu, baru HOG (sama seperti di notebook)
    return np.concatenate([ekstrak_warna(img), ekstrak_hog(img)])
