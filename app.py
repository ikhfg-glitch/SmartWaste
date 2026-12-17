from pathlib import Path
import base64

import cv2
import joblib
import numpy as np
from flask import Flask, render_template, request

from fitur import ekstrak_fitur


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_sampah.pkl"
MODEL_RF_GB_PATH = BASE_DIR / "model_rf_gb.pkl"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

AMBANG_YAKIN = 0.5
EKSTENSI_BOLEH = {"jpg", "jpeg", "png", "webp"}

DAFTAR_MODEL = [
    ("Ensemble 3 Algoritma", "Random Forest + Gradient Boosting + SVM", MODEL_PATH),
    ("Ensemble 2 Algoritma", "Gradient Boosting + Random Forest", MODEL_RF_GB_PATH),
]
models = []
model_error = None

try:
    for judul, algoritma, lokasi in DAFTAR_MODEL:
        if not lokasi.exists():
            model_error = (
                f"File {lokasi.name} belum ditemukan. "
                "Jalankan train_model.py terlebih dahulu."
            )
            break
        models.append((judul, algoritma, joblib.load(lokasi)))
except Exception as exc:
    model_error = f"Model gagal dimuat: {exc}"


def ekstensi_valid(nama_file):
    return (
        "." in nama_file
        and nama_file.rsplit(".", 1)[1].lower() in EKSTENSI_BOLEH
    )


def buat_preview(img):
    tinggi, lebar = img.shape[:2]
    skala = 480 / max(tinggi, lebar)

    if skala < 1:
        img = cv2.resize(
            img,
            (int(lebar * skala), int(tinggi * skala))
        )

    berhasil, buffer = cv2.imencode(
        ".jpg",
        img,
        [cv2.IMWRITE_JPEG_QUALITY, 85]
    )

    if not berhasil:
        return None

    gambar_base64 = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{gambar_base64}"


@app.route("/")
def index():
    return render_template(
        "index.html",
        model_error=model_error
    )


@app.route("/prediksi", methods=["POST"])
def prediksi():
    if model_error:
        return render_template(
            "index.html",
            error=model_error,
            model_error=model_error
        )

    file = request.files.get("foto")

    if file is None or file.filename == "":
        return render_template(
            "index.html",
            error="Pilih foto sampah terlebih dahulu.",
            model_error=model_error
        )

    if not ekstensi_valid(file.filename):
        return render_template(
            "index.html",
            error="Format gambar harus JPG, JPEG, PNG, atau WEBP.",
            model_error=model_error
        )

    data = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if img is None:
        return render_template(
            "index.html",
            error="Gambar tidak dapat dibaca. Silakan gunakan gambar lain.",
            model_error=model_error
        )

    fitur = ekstrak_fitur(img).reshape(1, -1)
    hasil_ensemble = []

    for judul, algoritma, model in models:
        probabilitas = model.predict_proba(fitur)[0]
        urutan = np.argsort(probabilitas)[::-1]

        semua = [
            {
                "kelas": str(model.classes_[i]),
                "persen": round(float(probabilitas[i]) * 100, 1)
            }
            for i in urutan
        ]

        hasil_ensemble.append({
            "judul": judul,
            "algoritma": algoritma,
            "hasil": semua[0],
            "semua": semua,
            "yakin": bool(probabilitas[urutan[0]] >= AMBANG_YAKIN),
        })

    return render_template(
        "index.html",
        hasil_ensemble=hasil_ensemble,
        gambar=buat_preview(img),
        model_error=model_error
    )


@app.errorhandler(413)
def file_kebesaran(error):
    return render_template(
        "index.html",
        error="Ukuran gambar terlalu besar. Maksimal 8 MB.",
        model_error=model_error
    ), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
