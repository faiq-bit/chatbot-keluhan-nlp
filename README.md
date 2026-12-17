# Chatbot Klasifikasi Keluhan Pelanggan

Proyek Akhir Natural Language Processing - Faiq, Naswa, Muhid, Aan

Chatbot customer service yang mendeteksi apakah pesan pelanggan berisi **keluhan** atau
**bukan keluhan**, dilatih dari 1.819 ulasan Shopee dan Tokopedia di Google Play Store.

## Isi folder

| File/folder | Isi |
|---|---|
| `scraping_ulasan.py` | Mengambil ulasan dari Google Play Store |
| `preprocessing.py` | Case folding, cleaning, tokenisasi, normalisasi slang, stopword, stemming |
| `train.py` | Membandingkan 4 model (NB, NB+SMOTE, SVM, SVM+SMOTE) dan menyimpan model terbaik |
| `app.py` | Aplikasi chatbot (Streamlit) |
| `data/ulasan_berlabel.csv` | Data hasil labeling manual |
| `data/ulasan_preprocessed.csv` | Data setelah preprocessing |
| `model/model_terbaik.joblib` | Model terlatih yang dipakai chatbot |
| `hasil/` | Tabel perbandingan, laporan per model, grafik, confusion matrix |

## Menjalankan di laptop

```
pip install -r requirements.txt
streamlit run app.py
```

Browser akan terbuka otomatis di http://localhost:8501

## Melatih ulang model (misalnya setelah label diperbaiki)

Ganti `data/ulasan_berlabel.csv`, lalu jalankan:

```
python train.py
```
