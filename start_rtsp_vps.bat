@echo off
title BOVISION Edge-to-VPS Streamer (MediaMTX Laptop -> YOLO -> VPS 10.33.109.63)
cd /d "%~dp0"

echo ============================================================================
echo   BOVISION EDGE AI STREAMER -> VPS (10.33.109.63)
echo   Alur: STB (Tailscale) -> MediaMTX Laptop (:8554) -> YOLO -> Web VPS
echo ============================================================================
echo.

if "%BOVISION_BACKEND_URL%"=="" set "BOVISION_BACKEND_URL=http://10.33.109.63"
echo [TARGET VPS] %BOVISION_BACKEND_URL%
echo.

C:\Python314\python.exe ai-cctv\infer_rtsp.py
pause
