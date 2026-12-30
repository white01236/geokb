@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting GeoKB at http://127.0.0.1:8000 ...
python server.py
pause
