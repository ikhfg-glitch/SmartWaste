import cv2
import joblib
import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from fitur import ekstrak_fitur
from train_model import (
    BASE_DIR,
    GB_MAX_DEPTH,
    GB_N_ESTIMATORS,
    IMAGE_EXTENSIONS,
    MODEL_RF_GB_PATH,
    RF_N_ESTIMATORS,
    cari_folder_kelas,
)


def baca_dataset():
    """Ubah semua gambar di folder dataset menjadi fitur (X) dan label (y)."""
    _, folder_kelas = cari_folder_kelas(BASE_DIR / "dataset")
    X, y = [], []

    for folder in folder_kelas:
        print("Membaca kelas:", folder.name)
        for path in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            img = cv2.imread(str(path))
            if img is not None:
                X.append(ekstrak_fitur(img))
                y.append(folder.name)

    return np.array(X, dtype=np.float32), np.array(y)


def main():
    X, y = baca_dataset()

    # Pembagian data sama persis dengan train_model.py
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS, random_state=42, n_jobs=-1
    )
    gb = GradientBoostingClassifier(
        n_estimators=GB_N_ESTIMATORS,
        learning_rate=0.1,
        max_depth=GB_MAX_DEPTH,
        random_state=42,
    )
    model = VotingClassifier(
        estimators=[("Random Forest", rf), ("Gradient Boosting", gb)],
        voting="soft",
    )

    print("Melatih ensemble RF + GB...")
    model.fit(X_train, y_train)

    prediksi = model.predict(X_test)
    print("Akurasi:", accuracy_score(y_test, prediksi))
    print(classification_report(y_test, prediksi, zero_division=0))

    joblib.dump(model, MODEL_RF_GB_PATH, compress=3)
    print("Disimpan ke", MODEL_RF_GB_PATH)


if __name__ == "__main__":
    main()
