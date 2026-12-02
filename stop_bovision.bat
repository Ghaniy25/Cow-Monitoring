@echo off
title Stop BOVISION Services
echo Menghentikan layanan BOVISION (YOLO, Web Backend, MediaMTX)...
taskkill /FI "WINDOWTITLE eq BOVISION-YOLO-RTSP*" /T /F >NUL 2>&1
taskkill /FI "WINDOWTITLE eq BOVISION-Backend*" /T /F >NUL 2>&1
taskkill /IM "mediamtx.exe" /F >NUL 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000 " ^| findstr "LISTENING"') do taskkill /F /PID %%a >NUL 2>&1
echo Semua layanan BOVISION berhasil dihentikan.
timeout /t 2 >NUL
