@echo off
setlocal
cd /d "%~dp0"
title WasteVision - Setup, Training, dan Web App

echo ================================================
echo       WASTEVISION - KLASIFIKASI SAMPAH
echo ================================================
echo.

REM Cari Python 3 yang tersedia di Windows.
where py >nul 2>nul
if not errorlevel 1 (
    set "PYTHON_LAUNCHER=py -3"
) else (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Python 3 belum terdeteksi.
        echo Install Python 3.11 sampai 3.14 dari https://www.python.org/downloads/
        echo Saat instalasi, centang Add Python to PATH.
        pause
        exit /b 1
    )
    set "PYTHON_LAUNCHER=python"
)

for /f "tokens=1,2 delims=. " %%a in ('%PYTHON_LAUNCHER% -c "import sys; print(str(sys.version_info.major)+'.'+str(sys.version_info.minor))"') do (
    set "PY_MAJOR=%%a"
    set "PY_MINOR=%%b"
)

if not "%PY_MAJOR%"=="3" goto versi_tidak_didukung
if %PY_MINOR% LSS 11 goto versi_tidak_didukung
if %PY_MINOR% GTR 14 goto versi_tidak_didukung

echo Python terdeteksi: %PY_MAJOR%.%PY_MINOR%
echo Python 3.14 terdeteksi dan akan menggunakan library versi kompatibel.
echo Python 3.11-3.14 didukung.
echo.

if not exist "venv\Scripts\python.exe" (
    echo [1/5] Membuat virtual environment...
    %PYTHON_LAUNCHER% -m venv venv
    if errorlevel 1 goto gagal
) else (
    echo [1/5] Virtual environment sudah tersedia.
)

call "venv\Scripts\activate.bat"
echo.
echo [2/5] Memasang library...
python -m pip install --upgrade pip
if errorlevel 1 goto gagal
python -m pip install -r requirements.txt
if errorlevel 1 goto gagal

echo.
set "PERLU_TRAINING="
if not exist "model_sampah.pkl" set "PERLU_TRAINING=1"
if not exist "model_rf_gb.pkl" set "PERLU_TRAINING=1"

if defined PERLU_TRAINING (
    echo [3/5] Mengunduh dataset RealWaste dari UCI...
    python download_dataset.py
    if errorlevel 1 goto gagal
    echo.
    echo [4/5] Melatih model sesuai algoritma proyek...
    echo Training dapat memerlukan waktu dan RAM/CPU yang cukup besar.
    python train_model.py dataset
    if errorlevel 1 goto gagal
) else (
    echo [3/5] Kedua file model sudah ada. Download dilewati.
    echo [4/5] Training dilewati.
)

echo.
echo [5/5] Menjalankan Flask...
echo Buka browser: http://127.0.0.1:5000
echo Jangan tutup jendela ini selama web digunakan.
echo Tekan CTRL+C untuk menghentikan server.
echo.
python app.py
goto selesai

:versi_tidak_didukung
echo Versi Python yang terdeteksi tidak didukung: %PY_MAJOR%.%PY_MINOR%
echo Gunakan Python 3.11, 3.12, 3.13, atau 3.14.
pause
exit /b 1

:gagal
echo.
echo Ada proses yang gagal. Baca pesan error di atas.
echo Periksa internet, ruang penyimpanan, dan versi Python.
pause
exit /b 1

:selesai
pause
endlocal
