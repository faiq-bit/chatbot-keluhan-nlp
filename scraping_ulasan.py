# ============================================================
# Scraping Ulasan Google Play Store
# Proyek: Klasifikasi Keluhan Pelanggan pada Ulasan Aplikasi E-Commerce
# Jalankan di Google Colab (colab.research.google.com)
# ============================================================

# Sel 1 - install library (khusus di Colab, hapus tanda # di depan baris di bawah)
# !pip install google-play-scraper

import time
import pandas as pd
from google_play_scraper import reviews, Sort

# ------------------------------------------------------------
# PENGATURAN
# ID aplikasi diambil dari link Play Store, contoh:
# https://play.google.com/store/apps/details?id=com.shopee.id
#                                               ^^^^^^^^^^^^ ini ID-nya
# ------------------------------------------------------------
APLIKASI = {
    "Shopee": "com.shopee.id",
    "Tokopedia": "com.tokopedia.tkpd",
}
JUMLAH_PER_BINTANG = 200   # 200 ulasan x 5 bintang x 2 aplikasi = +/- 2.000 ulasan
MIN_KATA = 1               # ulasan pendek seperti "jelek" atau "barang jelek" tetap dipakai


def ambil_ulasan(app_id, bintang, jumlah):
    """Ambil ulasan terbaru untuk satu aplikasi dengan rating bintang tertentu."""
    hasil, token = [], None
    while len(hasil) < jumlah:
        batch, token = reviews(
            app_id,
            lang="id",            # ulasan berbahasa Indonesia
            country="id",         # Play Store Indonesia
            sort=Sort.NEWEST,
            count=min(100, jumlah - len(hasil)),
            filter_score_with=bintang,
            continuation_token=token,
        )
        if not batch:
            break
        hasil.extend(batch)
        time.sleep(1)             # jeda agar tidak diblokir
    return hasil


semua = []
for nama, app_id in APLIKASI.items():
    for bintang in range(1, 6):
        data = ambil_ulasan(app_id, bintang, JUMLAH_PER_BINTANG)
        for d in data:
            semua.append({
                "aplikasi": nama,
                "tanggal": d["at"],
                "rating": d["score"],
                "ulasan": d["content"],
            })
        print(f"{nama} - bintang {bintang}: {len(data)} ulasan")

df = pd.DataFrame(semua)

# Bersihkan data mentah
df = df.dropna(subset=["ulasan"])
df = df.drop_duplicates(subset=["ulasan"])
df = df[df["ulasan"].str.split().str.len() >= MIN_KATA]
# buang ulasan tanpa huruf sama sekali, misal hanya emoji "👍👍" atau "...."
df = df[df["ulasan"].str.contains(r"[A-Za-z]", regex=True)]

# Acak urutan, lalu tambahkan kolom label kosong untuk diisi manual
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df["label"] = ""   # isi dengan: keluhan / bukan_keluhan

print("Total ulasan setelah dibersihkan:", len(df))
df.to_csv("ulasan_mentah.csv", index=False)

# Di Colab, unduh hasilnya ke laptop:
# from google.colab import files
# files.download("ulasan_mentah.csv")
