@echo off
cd /d "%~dp0"
echo Starting ASTRA Backend API on http://127.0.0.1:8000 ...
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
