"""
Preprocessing teks ulasan berbahasa Indonesia.
Dipakai bersama oleh train.py (saat training) dan app.py (saat chatbot berjalan),
supaya teks diproses dengan cara yang persis sama.

Tahapan:
1. Case folding        -> semua huruf kecil
2. Cleaning            -> hapus URL, mention, angka, emoji, tanda baca; huruf berulang dirapikan
3. Tokenisasi          -> pecah kalimat menjadi kata
4. Normalisasi slang   -> "gak", "ga", "gk" -> "tidak", "bgt" -> "banget", dst.
5. Stopword removal    -> hapus kata umum (stopword Sastrawi), KECUALI kata penanda keluhan
                          seperti "tidak", "belum", "bisa", "kenapa", "tolong"
6. Stemming            -> ubah ke kata dasar dengan Sastrawi ("pengiriman" -> "kirim")
"""
import re
from functools import lru_cache

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# ---------------------------------------------------------------
# Kamus normalisasi kata tidak baku (slang) yang sering muncul di ulasan
# ---------------------------------------------------------------
KAMUS_SLANG = {
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "ngga": "tidak", "nggak": "tidak",
    "nggk": "tidak", "engga": "tidak", "enggak": "tidak", "tdk": "tidak", "g": "tidak",
    "kagak": "tidak", "kaga": "tidak", "ndak": "tidak", "gabisa": "tidak bisa",
    "gbsa": "tidak bisa", "gbisa": "tidak bisa", "gajelas": "tidak jelas",
    "blm": "belum", "blum": "belum", "udh": "sudah", "udah": "sudah", "sdh": "sudah", "dah": "sudah",
    "bgt": "banget", "bngt": "banget", "bgtt": "banget", "bet": "banget",
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "tuk": "untuk",
    "sy": "saya", "aku": "saya", "gw": "saya", "gue": "saya", "gua": "saya", "ak": "saya",
    "krn": "karena", "karna": "karena", "soalnya": "karena",
    "tp": "tapi", "tpi": "tapi", "trs": "terus", "trus": "terus",
    "jg": "juga", "aja": "saja", "aj": "saja", "sja": "saja",
    "bs": "bisa", "bsa": "bisa", "lg": "lagi", "lgi": "lagi",
    "knp": "kenapa", "knapa": "kenapa", "napa": "kenapa",
    "pdhl": "padahal", "pdhal": "padahal", "padahl": "padahal",
    "skrg": "sekarang", "skrng": "sekarang", "skg": "sekarang",
    "mulu": "terus", "mlu": "terus",
    "apk": "aplikasi", "app": "aplikasi", "apl": "aplikasi", "aplikasinya": "aplikasi",
    "co": "checkout", "cekout": "checkout", "chekout": "checkout", "ceckout": "checkout",
    "ongkos": "ongkir", "gratong": "gratis ongkir", "freeong": "gratis ongkir",
    "vocer": "voucher", "voucer": "voucher", "pocer": "voucher", "vocher": "voucher", "vcr": "voucher",
    "brg": "barang", "brng": "barang", "pengirimannya": "pengiriman",
    "lemot": "lambat", "lelet": "lambat", "lmbt": "lambat", "lama": "lama",
    "mantul": "mantap", "mantab": "mantap", "mntap": "mantap", "mantep": "mantap", "nantap": "mantap",
    "bgus": "bagus", "bgs": "bagus", "baguss": "bagus",
    "cs": "customer service", "min": "admin", "mimin": "admin",
    "paylater": "paylater", "spaylater": "paylater", "paylatter": "paylater", "payletter": "paylater",
    "eror": "error", "erorr": "error", "ngebug": "bug", "ngelag": "lag", "ngeleg": "lag",
}

# Kata yang TIDAK dibuang walaupun ada di daftar stopword,
# karena penting untuk membedakan keluhan (negasi, pertanyaan masalah, permintaan perbaikan)
KATA_PENTING = {
    "tidak", "belum", "bisa", "kenapa", "mengapa", "tanpa", "tapi", "tetapi", "namun",
    "tolong", "harus", "masih", "lagi", "sudah", "sampai", "ok", "kembali",
}

_stemmer = StemmerFactory().create_stemmer()
STOPWORDS = set(StopWordRemoverFactory().get_stop_words()) - KATA_PENTING


@lru_cache(maxsize=None)
def _stem(kata: str) -> str:
    return _stemmer.stem(kata)


def bersihkan(teks: str) -> str:
    """Tahap 1-2: case folding dan cleaning."""
    teks = str(teks).lower()
    teks = re.sub(r"http\S+|www\.\S+", " ", teks)          # URL
    teks = re.sub(r"@\w+|#\w+", " ", teks)                  # mention & hashtag
    teks = re.sub(r"(\w)²", r"\1 \1", teks)                 # "barang²" -> "barang barang"
    teks = re.sub(r"[^a-z\s]", " ", teks)                   # angka, emoji, tanda baca
    teks = re.sub(r"(.)\1{2,}", r"\1", teks)                # "lamaaaa" -> "lama"
    return re.sub(r"\s+", " ", teks).strip()


def preprocess(teks: str) -> str:
    """Seluruh tahap preprocessing. Mengembalikan teks bersih (kata dipisah spasi)."""
    token = bersihkan(teks).split()                                   # tokenisasi
    token = " ".join(KAMUS_SLANG.get(t, t) for t in token).split()   # normalisasi slang
    token = [t for t in token if t not in STOPWORDS and len(t) > 1]   # stopword removal
    token = [_stem(t) for t in token]                                 # stemming
    return " ".join(token)


if __name__ == "__main__":
    contoh = [
        "Pengiriman lamaaa bgt, paket gak sampe2 udah 2 minggu!!! 😡",
        "Aplikasinya bagus, banyak promo dan gratis ongkir 👍",
        "kenapa voucher gabisa dipake pas CO??",
    ]
    for c in contoh:
        print(f"{c}\n  -> {preprocess(c)}\n")
