# Dashboard Forecasting Pajak Dalam Negeri

Dashboard Streamlit + Plotly yang menjalankan ulang analisis notebook
`Pajak_Dalam_Negeri_EDA_Modeling_Gabungan.ipynb` dengan parameter yang sama.

## Tampilan (UI/UX)
- Tema netral (abu hangat + slate) di `.streamlit/config.toml` dan CSS di `app.py`.
- Ringkasan cepat di bagian atas: realisasi terakhir, model terbaik, prediksi awal dan akhir.
- Pengaturan (slider, pilihan model) ada di dalam tiap tab, tepat di atas grafik yang dipengaruhinya.
- Sidebar hanya berisi panduan singkat dan parameter tetap.
- Tab Kesimpulan dimulai dari kesimpulan, lalu rincian dibagi ke sub-tab.

## Struktur
```
pajak_dashboard/
├── app.py
├── requirements.txt
├── README.md
├── .streamlit/config.toml
└── data/
    ├── processed/pajak_dalam_negeri.csv   # input utama (Tahun, Tanggal, Nilai_Miliar_Rp, Pajak_Dalam_Negeri)
    └── reference/                         # output notebook, hanya untuk verifikasi konsistensi
        ├── history.csv  metrics.csv  forecast.csv  stationarity_summary.csv
```

## Menjalankan
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Untuk memakai data baru, ganti `data/processed/pajak_dalam_negeri.csv` dengan format kolom yang sama
(hasil sel "Load Data Mentah" di notebook), lalu jalankan ulang. Parameter model ada di bagian KONFIGURASI `app.py`.
