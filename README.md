# Dasbor Analitik Inventaris & Proyeksi Permintaan — Toko Listrik Bina Harja (A26-CS300)

Paket ini sudah berisi seluruh kode aplikasi Streamlit serta artefak `test_predictions.parquet`, `restock_model_7d.joblib`, dan `restock_model_14d.joblib`.

## Cara Menjalankan di Windows (Super Praktis)

1. **Ekstrak** file `dashboard-bina-harja.zip` ini ke laptop kamu.
2. *(Opsional tapi disarankan)* Salin file `bina_harja_cleaned.csv` (atau `wrangled_full.parquet`) dari Google Drive kamu ke dalam folder `data/`.
   - Jika belum disalin pun, aplikasi tetap bisa langsung dijalankan dalam mode pratinjau otomatis atau kamu bisa mengunggah `bina_harja_cleaned.csv` langsung lewat menu **Pembaruan Data Berkala** di dalam aplikasi.
3. **Jalankan aplikasi:**
   - **Cara Otomatis:** Klik dua kali file `jalankan_dashboard.bat`.
   - **Cara via Terminal VS Code:** Buka folder ini di VS Code, buka terminal (`Ctrl + ~`), lalu ketik:
     ```bash
     pip install -r requirements.txt
     streamlit run app.py
     ```
4. Browser akan terbuka otomatis di `http://localhost:8501`.
