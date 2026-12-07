@echo off
echo ============================================================
echo   Dasbor Streamlit - Toko Listrik Bina Harja (A26-CS300)
echo ============================================================
echo.
echo [1/2] Menginstal library yang dibutuhkan...
pip install -r requirements.txt
echo.
echo [2/2] Menjalankan aplikasi Streamlit di browser...
streamlit run app.py
pause
