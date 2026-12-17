from pathlib import Path
import sys
import cv2
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from fitur import ekstrak_fitur

RF_N_ESTIMATORS = 5
GB_N_ESTIMATORS = 5
GB_MAX_DEPTH = 1
SVM_C = 1.0
WEIGHT_RF = 0.4
WEIGHT_GB = 0.2
WEIGHT_SVM = 0.4

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_sampah.pkl"
MODEL_RF_GB_PATH = BASE_DIR / "model_rf_gb.pkl"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def cari_folder_kelas(lokasi):
    """Temukan folder yang berisi subfolder kelas, termasuk di dalam folder ZIP."""
    root = Path(lokasi).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {root}")
    candidates = [root] + [p for p in root.rglob("*") if p.is_dir()]
    for folder in candidates:
        class_dirs = []
        try:
            for child in folder.iterdir():
                if child.is_dir() and any(
                    f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
                    for f in child.iterdir()
                ):
                    class_dirs.append(child)
        except PermissionError:
            continue
        if len(class_dirs) >= 2:
            return folder, sorted(class_dirs, key=lambda p: p.name.lower())
    raise RuntimeError("Folder kelas dataset tidak ditemukan. Periksa hasil ekstraksi RealWaste.")


def main():
    from train_model import EnsembleDenganWeight, EnsembleTanpaWeight

    dataset_path = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE_DIR / "dataset"
    dataset_root, class_dirs = cari_folder_kelas(dataset_path)
    print("Folder dataset:", dataset_root)
    print("Kelas ditemukan:", [p.name for p in class_dirs])

    X_list, y_list = [], []
    for folder in class_dirs:
        files = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: p.name.lower(),
        )
        berhasil = 0
        for path in files:
            img = cv2.imread(str(path))
            if img is None:
                print("Gagal membaca:", path)
                continue
            X_list.append(ekstrak_fitur(img))
            y_list.append(folder.name)
            berhasil += 1
        print(f"Selesai {folder.name}: {berhasil} gambar")

    if not X_list:
        raise RuntimeError("Tidak ada gambar yang berhasil dibaca.")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list)
    print("Bentuk X:", X.shape)
    print("Jumlah gambar:", len(y))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model_rf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS, random_state=42, n_jobs=-1
    )
    model_gb = GradientBoostingClassifier(
        n_estimators=GB_N_ESTIMATORS,
        learning_rate=0.1,
        max_depth=GB_MAX_DEPTH,
        random_state=42,
    )
    model_svm = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=SVM_C, probability=True, random_state=42),
    )
    for nama, model in [("Random Forest", model_rf), ("Gradient Boosting", model_gb), ("SVM", model_svm)]:
        print(f"Melatih {nama}. Jangan tutup jendela ini...")
        model.fit(X_train, y_train)

    ensemble_weight = EnsembleDenganWeight(model_rf, model_gb, model_svm)
    ensemble_tanpa_weight = EnsembleTanpaWeight(model_rf, model_gb, model_svm)

    # Tampilkan perhitungan menggunakan probabilitas aktual dari data test.
    tampilkan_perhitungan_manual(model_rf, model_gb, model_svm, X_test, y_test)

    daftar_model = [
        ("Ensemble RF + GB + SVM dengan weight", ensemble_weight, MODEL_PATH),
        ("Ensemble RF + GB + SVM tanpa weight", ensemble_tanpa_weight, MODEL_RF_GB_PATH),
    ]
    for nama, model, lokasi in daftar_model:
        print(f"\nEvaluasi {nama}")
        prediksi = model.predict(X_test)
        print(f"Akurasi data test {nama}:", accuracy_score(y_test, prediksi))
        print(classification_report(y_test, prediksi, zero_division=0))
        joblib.dump(model, lokasi, compress=3)
        print("Model berhasil disimpan:", lokasi)


class EnsembleTanpaWeight:
    def __init__(self, model_rf, model_gb, model_svm):
        self.model_rf = model_rf
        self.model_gb = model_gb
        self.model_svm = model_svm
        self.classes_ = model_rf.classes_

    def predict_proba(self, X):
        proba_rf = self.model_rf.predict_proba(X)
        proba_gb = self.model_gb.predict_proba(X)
        proba_svm = self.model_svm.predict_proba(X)

        return (proba_rf + proba_gb + proba_svm) / 3

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class EnsembleDenganWeight(EnsembleTanpaWeight):
    def predict_proba(self, X):
        proba_rf = self.model_rf.predict_proba(X)
        proba_gb = self.model_gb.predict_proba(X)
        proba_svm = self.model_svm.predict_proba(X)

        return (proba_rf * WEIGHT_RF) + (proba_gb * WEIGHT_GB) + (proba_svm * WEIGHT_SVM)


def tampilkan_perhitungan_manual(model_rf, model_gb, model_svm, X_test, y_test, indeks=0):
    """Tampilkan hanya probabilitas aktual model untuk satu data test."""
    x_satu = X_test[indeks].reshape(1, -1)

    proba_rf = model_rf.predict_proba(x_satu)[0]
    proba_gb = model_gb.predict_proba(x_satu)[0]
    proba_svm = model_svm.predict_proba(x_satu)[0]

    classes = model_rf.classes_

    print("\n" + "=" * 70)
    print("PROBABILITAS AKTUAL MODEL DATA TEST")
    print("=" * 70)
    print("Indeks data test:", indeks)
    print("Label sebenarnya:", y_test[indeks])
    print("Urutan kelas:", list(classes))
    print("Probabilitas RF :", [f"{nilai:.10f}" for nilai in proba_rf])
    print("Probabilitas GB :", [f"{nilai:.10f}" for nilai in proba_gb])
    print("Probabilitas SVM:", [f"{nilai:.10f}" for nilai in proba_svm])
    print("=" * 70)


if __name__ == "__main__":
    main()
