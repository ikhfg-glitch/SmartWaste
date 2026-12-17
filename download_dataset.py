from pathlib import Path
from urllib.request import Request, urlopen
import zipfile
import sys

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
ZIP_PATH = BASE_DIR / "realwaste.zip"
URL = "https://archive.ics.uci.edu/static/public/908/realwaste.zip"


def dataset_sudah_ada():
    if not DATA_DIR.exists():
        return False
    return any(DATA_DIR.rglob("*.jpg")) or any(DATA_DIR.rglob("*.JPG"))


def main():
    if dataset_sudah_ada():
        print("Dataset sudah tersedia. Download dilewati.")
        return

    print("Mengunduh dataset RealWaste dari UCI Machine Learning Repository.")
    print("Ukuran unduhan sekitar 656 MB. Pastikan koneksi internet stabil.\n")
    request = Request(URL, headers={"User-Agent": "WasteVision-Student-Project/1.0"})

    try:
        with urlopen(request, timeout=90) as response:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            with ZIP_PATH.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        percent = downloaded * 100 / total
                        print(f"\rDownload: {percent:5.1f}% ({downloaded / 1048576:.0f} MB)", end="", flush=True)
        print("\n\nMengekstrak dataset. Tunggu sampai selesai...")
        DATA_DIR.mkdir(exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH, "r") as archive:
            archive.extractall(DATA_DIR)
        ZIP_PATH.unlink(missing_ok=True)
        if not dataset_sudah_ada():
            raise RuntimeError("Arsip berhasil diekstrak, tetapi gambar JPG tidak ditemukan.")
        print("Dataset berhasil disiapkan.")
    except Exception as exc:
        ZIP_PATH.unlink(missing_ok=True)
        print(f"\nGagal menyiapkan dataset: {exc}")
        print("Periksa internet dan ruang penyimpanan, lalu jalankan BAT lagi.")
        sys.exit(1)


if __name__ == "__main__":
    main()
