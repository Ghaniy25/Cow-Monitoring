@echo off
title BOVISION Auto-Starter - MediaMTX + Web Backend + YOLO + Tailscale
cd /d "%~dp0"

echo ========================================================
echo   BOVISION COW MONITORING - AUTO STARTUP SYSTEM
echo ========================================================

:: 1. Pastikan MediaMTX RTSP Server port 8554 berjalan
tasklist /FI "IMAGENAME eq mediamtx.exe" 2>NUL | find /I /N "mediamtx.exe" >NUL
if "%ERRORLEVEL%"=="0" goto :mediamtx_ok

for %%P in (
    "D:\tumbal\mediamtx_v1.21.1_windows_amd64\mediamtx.exe"
    "%~dp0mediamtx.exe"
    "D:\project\pmld 2026\mediamtx.exe"
    "D:\mediamtx\mediamtx.exe"
    "%USERPROFILE%\Downloads\mediamtx.exe"
    "%USERPROFILE%\Downloads\mediamtx\mediamtx.exe"
    "%USERPROFILE%\Desktop\mediamtx.exe"
    "C:\mediamtx\mediamtx.exe"
) do (
    if exist "%%~P" (
        echo [START] Menjalankan MediaMTX dari %%~P ...
        start "BOVISION-MediaMTX" /MIN /D "%%~dpP" "%%~P"
        goto :mediamtx_done
    )
)
echo [INFO] mediamtx.exe tidak ditemukan di lokasi standar, lanjut ke Backend...
goto :mediamtx_done

:mediamtx_ok
echo [OK] MediaMTX sudah berjalan.

:mediamtx_done

:: 2. Bersihkan proses Backend atau YOLO lama agar selalu memakai kode terbaru
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000 " ^| findstr "LISTENING"') do (
    echo [RESTART] Menghentikan proses lama di Port 8000 - PID %%a ...
    taskkill /F /PID %%a >NUL 2>&1
)

:: 3. Jalankan FastAPI Backend dan Web Dashboard di Port 8000
echo [START] Menjalankan BOVISION Web Backend main.py di port 8000...
start "BOVISION-Backend" /MIN cmd /k "cd /d ""%~dp0"" && C:\Python314\python.exe main.py"
timeout /t 3 /nobreak >NUL

:: 4. Aktifkan Domain Publik Tailscale Funnel di Port 8000
if not exist "C:\Program Files\Tailscale\tailscale.exe" goto :skip_ts
echo [START] Mengaktifkan Tailscale Funnel pada port 8000...
"C:\Program Files\Tailscale\tailscale.exe" funnel --bg 8000
:skip_ts

echo [OK] YOLO infer_rtsp.py otomatis dijalankan oleh main.py dan terkoneksi ke Lokal + VPS.
echo.
echo [SELESAI] Semua layanan BOVISION telah dijalankan!
echo Buka Dashboard: http://localhost:8000/dashboard
timeout /t 4 >NUL
