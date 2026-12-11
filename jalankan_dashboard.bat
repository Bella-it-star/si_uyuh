@echo off
cd /d "%~dp0"
echo Menjalankan Dashboard Si Uyuh...
python -m streamlit run app.py
pause
