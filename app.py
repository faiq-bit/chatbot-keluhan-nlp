"""
Chatbot Customer Service: deteksi keluhan pelanggan.

Jalankan di laptop:   streamlit run app.py
"""
import base64
import html
import json
from pathlib import Path
import random
from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import streamlit as st

from preprocessing import preprocess

AMBANG_YAKIN = 0.70  # di bawah ini, pesan diteruskan ke petugas untuk ditinjau manual

CONTOH_PESAN = [
    "Paket saya sudah 10 hari belum sampai, status masih di gudang",
    "Pengiriman cepat, barang sesuai deskripsi, mantap",
    "Refund sudah 2 minggu belum masuk ke saldo saya",
    "Tolong tambahkan fitur mode gelap biar mata tidak capek",
    "Tidak bisa login, katanya OTP salah terus padahal sudah benar",
    "Cara ganti alamat pengiriman gimana ya",
    "Barang yang datang rusak dan penjual tidak mau tanggung jawab",
    "Belanja di sini selalu puas, seller ramah dan responsif",
    "Saldo terpotong tapi pesanan gagal dibuat",
]

st.set_page_config(page_title="Chatbot Deteksi Keluhan", page_icon="💬", layout="centered")

# ---------------------------------------------------------------
# Gaya tampilan (CSS)
# ---------------------------------------------------------------
st.markdown("""
<style>
.block-container {padding-top: 3.6rem; max-width: 760px;}
.chat-window {border: 1px solid #E3E6EE; border-radius: 20px; overflow: hidden;
              box-shadow: 0 6px 24px rgba(30, 41, 59, 0.08); margin-bottom: 14px;}
.chat-header {display: flex; align-items: center; gap: 12px; padding: 14px 18px;
              background: #4338CA; color: #FFFFFF;}
.chat-avatar {width: 42px; height: 42px; border-radius: 50%; background: #FFFFFF;
              display: flex; align-items: center; justify-content: center; font-size: 22px;}
.chat-avatar img, .mini-avatar img {width: 100%; height: 100%; object-fit: cover; border-radius: 50%;}
.mini-avatar {width: 30px; height: 30px; border-radius: 50%; background: #FFFFFF; flex: 0 0 30px;
              display: flex; align-items: center; justify-content: center; font-size: 16px;
              margin-right: 8px; align-self: flex-end; box-shadow: 0 1px 2px rgba(0,0,0,0.08); overflow: hidden;}
.chat-avatar {overflow: hidden;}
.chat-name {font-weight: 700; font-size: 1.02rem; line-height: 1.2;}
.chat-status {font-size: 0.8rem; opacity: 0.9;}
.dot {display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #4ADE80; margin-right: 5px;}
.chat-body {background: #F1F3F9; height: calc(100vh - 500px); min-height: 260px; overflow-y: auto;
             display: flex; flex-direction: column-reverse;}
.chat-isi {padding: 18px 14px 10px;}
.tanggal {text-align: center; margin: 0 0 14px;}
.tanggal span {background: #E2E6F0; color: #4B5563; font-size: 0.72rem; padding: 3px 10px; border-radius: 8px;}
.row {display: flex; margin-bottom: 10px;}
.row.bot {justify-content: flex-start;}
.row.user {justify-content: flex-end;}
.bubble {max-width: 78%; padding: 9px 13px 6px; border-radius: 16px; font-size: 0.94rem; line-height: 1.45;
         box-shadow: 0 1px 2px rgba(0,0,0,0.06); color: #1F2937;}
.row.bot .bubble {background: #FFFFFF; border-top-left-radius: 4px;}
.row.user .bubble {background: #4338CA; color: #FFFFFF; border-top-right-radius: 4px;}
.jam {font-size: 0.68rem; text-align: right; margin-top: 3px; opacity: 0.6;}
.hasil {margin-top: 8px; padding-top: 7px; border-top: 1px dashed #E5E7EB; font-size: 0.78rem; color: #6B7280;}
.badge {display: inline-block; border-radius: 999px; padding: 2px 9px; font-size: 0.75rem; font-weight: 600; margin-right: 6px;}
.b-keluhan {background: #FEE2E2; color: #B91C1C;}
.b-bukan {background: #DCFCE7; color: #15803D;}
.b-tinjau {background: #FEF3C7; color: #B45309;}
.bar {height: 5px; background: #E5E7EB; border-radius: 999px; margin-top: 6px; overflow: hidden;}
.bar > div {height: 100%; border-radius: 999px;}
.kartu {border: 1px solid #E3E6EE; border-radius: 16px; padding: 16px 18px; background: #FFFFFF;
        box-shadow: 0 4px 16px rgba(30, 41, 59, 0.06);}
.kartu-atas {display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;}
.kartu-id {font-weight: 700; font-size: 1.05rem; color: #1F2937;}
.kartu-jam {font-size: 0.78rem; color: #6B7280;}
.pesan-pelanggan {background: #F1F3F9; border-radius: 12px; padding: 12px 14px; font-size: 0.95rem;
                  color: #1F2937; margin-bottom: 12px;}
.label-kecil {font-size: 0.75rem; color: #6B7280; margin-bottom: 4px;}
.status {display: inline-block; border-radius: 6px; padding: 2px 8px; font-size: 0.72rem; font-weight: 600;}
.s-tunggu {background: #E0E7FF; color: #3730A3;}
.s-selesai {background: #F3F4F6; color: #4B5563;}
[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #E3E6EE; border-radius: 14px;
                          padding: 12px 16px; box-shadow: 0 2px 8px rgba(30, 41, 59, 0.04);}
.st-key-daftar button {justify-content: flex-start; text-align: left; padding: 10px 14px;
                       border-radius: 12px; min-height: 0;}
.st-key-daftar button p {text-align: left; font-size: 0.88rem; line-height: 1.45;}
.st-key-daftar button div {justify-content: flex-start;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def muat_model():
    return joblib.load("model/model_terbaik.joblib")


@st.cache_data
def muat_ringkasan():
    with open("hasil/ringkasan_model_terbaik.json") as f:
        return json.load(f)


paket = muat_model()
model = paket["model"]


def klasifikasi(teks: str):
    """Mengembalikan (label, keyakinan). Label None jika teks tidak bisa diproses."""
    bersih = preprocess(teks)
    if not bersih:
        return None, 0.0
    proba = model.predict_proba([bersih])[0]
    i = proba.argmax()
    return model.classes_[i], float(proba[i])


def avatar_html() -> str:
    """Gambar avatar bot dari assets/avatar.png jika ada; jika tidak, emoji robot."""
    p = Path("assets/avatar.png")
    if p.exists():
        data = base64.b64encode(p.read_bytes()).decode()
        return f"<img src='data:image/png;base64,{data}' alt='avatar'>"
    return "🤖"


AVATAR = avatar_html()


def jam_sekarang() -> str:
    return datetime.now(ZoneInfo("Asia/Jakarta")).strftime("%H.%M")


KATEGORI = {
    "keluhan": ("Keluhan", "b-keluhan", "#EF4444", "🔴", "KLH"),
    "ditinjau": ("Perlu ditinjau", "b-tinjau", "#F59E0B", "🟡", "TJU"),
    "bukan": ("Bukan keluhan", "b-bukan", "#22C55E", "🟢", "MSG"),
}


def buat_tiket(teks: str, sumber: str = "Chatbot") -> dict | None:
    """Mengklasifikasi pesan dan mencatatnya sebagai tiket untuk dashboard petugas."""
    label, yakin = klasifikasi(teks)
    if label is None:
        return None
    if yakin < AMBANG_YAKIN:
        kategori = "ditinjau"
    elif label == "keluhan":
        kategori = "keluhan"
    else:
        kategori = "bukan"
    return {
        "id": f"{KATEGORI[kategori][4]}-{random.randint(10000, 99999)}",
        "jam": jam_sekarang(), "sumber": sumber, "teks": teks,
        "prediksi": label, "keyakinan": yakin, "kategori": kategori,
        "status": "Selesai" if kategori == "bukan" else "Menunggu",
        "label_akhir": label if kategori != "ditinjau" else None,
    }


KATA_TANYA = {"apa", "apakah", "kapan", "bagaimana", "gimana", "gmn", "cara", "kenapa", "mengapa",
              "berapa", "dimana", "mana", "siapa", "bisakah", "bolehkah"}


def tampak_pertanyaan(teks: str) -> bool:
    """Aturan sederhana untuk memilih kalimat balasan (bukan bagian dari model)."""
    kata = teks.lower().replace("?", " ").split()
    return teks.strip().endswith("?") or any(k in KATA_TANYA for k in kata)


def balasan_bot(t: dict | None) -> str:
    """Mengembalikan isi gelembung balasan bot (HTML)."""
    if t is None:
        return "Maaf, saya belum bisa memahami pesan Anda. Bisa ceritakan lebih detail? 🙏"
    nama, kelas, warna, _, _ = KATEGORI[t["kategori"]]
    if t["kategori"] == "ditinjau":
        nama = "Ditinjau petugas"
        isi = ("Terima kasih atas pesannya. Agar tidak salah tanggap, pesan Anda akan "
               "<b>ditinjau langsung oleh petugas Customer Service</b> kami. Mohon ditunggu ya 🙏")
    elif t["kategori"] == "keluhan":
        isi = ("Mohon maaf atas ketidaknyamanan yang Anda alami 🙏<br>"
               f"Keluhan Anda sudah kami catat dengan nomor tiket <b>{t['id']}</b> dan diteruskan "
               "ke tim Customer Service. Petugas kami akan segera menghubungi Anda.")
    elif tampak_pertanyaan(t["teks"]):
        isi = ("Terima kasih atas pertanyaannya 😊 Pertanyaan Anda sudah kami terima dan akan "
               "dijawab oleh petugas Customer Service kami secepatnya.")
    else:
        isi = "Terima kasih atas ulasan dan dukungannya! 😊 Senang bisa membantu kebutuhan belanja Anda."
    yakin = t["keyakinan"]
    return (isi + f"<div class='hasil'><span class='badge {kelas}'>{nama}</span>"
            f"terdeteksi <b>{t['prediksi'].replace('_', ' ')}</b> · keyakinan {yakin:.0%}"
            f"<div class='bar'><div style='width:{yakin:.0%};background:{warna}'></div></div></div>")


def gelembung(pesan: dict) -> str:
    sisi = "bot" if pesan["role"] == "assistant" else "user"
    isi = pesan["content"] if sisi == "bot" else html.escape(pesan["content"])
    foto = f"<div class='mini-avatar'>{AVATAR}</div>" if sisi == "bot" else ""
    return (f"<div class='row {sisi}'>{foto}<div class='bubble'>{isi}"
            f"<div class='jam'>{pesan['jam']}</div></div></div>")


# ---------------------------------------------------------------
# Tampilan
# ---------------------------------------------------------------
with st.sidebar:
    st.header("💬 Chatbot Deteksi Keluhan")
    halaman = st.radio("Menu", ["Chatbot", "Dashboard petugas", "Uji banyak ulasan (CSV)", "Tentang model"])
    st.divider()
    st.caption(f"Model: **{paket['nama']}** (TF-IDF)")
    st.caption(f"Dilatih dengan {paket['jumlah_data']} ulasan Shopee & Tokopedia")
    st.caption("Proyek Akhir NLP · Faiq, Naswa, Muhid, Aan")

if "tiket" not in st.session_state:
    st.session_state.tiket = []

if halaman == "Chatbot":
    if "riwayat" not in st.session_state:
        st.session_state.riwayat = [{"role": "assistant", "jam": jam_sekarang(),
                                     "content": "Halo! 👋 Saya asisten Customer Service. "
                                                "Ada yang bisa kami bantu hari ini?"}]

    isi_chat = "".join(gelembung(p) for p in st.session_state.riwayat)
    st.markdown(
        "<div class='chat-window'>"
        f"<div class='chat-header'><div class='chat-avatar'>{AVATAR}</div><div>"
        "<div class='chat-name'>Asisten Customer Service</div>"
        "<div class='chat-status'><span class='dot'></span>online · deteksi keluhan otomatis</div>"
        "</div></div>"
        f"<div class='chat-body'><div class='chat-isi'><div class='tanggal'><span>Hari ini</span></div>{isi_chat}</div></div>"
        "</div>", unsafe_allow_html=True)

    contoh = st.pills("Coba contoh pesan:", [
        "Paket saya sudah 2 minggu belum sampai, CS tidak membalas",
        "Aplikasinya bagus, banyak promo dan gratis ongkir",
        "Voucher pengguna baru tidak bisa dipakai pas checkout",
    ])
    k1, k2 = st.columns([3, 1], vertical_alignment="center")
    k1.caption("Keluhan dan pesan yang perlu ditinjau otomatis masuk ke menu **Dashboard petugas**.")
    if k2.button("🗑️ Hapus chat", width="stretch"):
        st.session_state.riwayat = st.session_state.riwayat[:1]
        st.session_state.terakhir = None
        st.rerun()

    teks = st.chat_input("Tulis pesan Anda...") or contoh
    if teks and teks != st.session_state.get("terakhir"):
        st.session_state.terakhir = teks
        st.session_state.riwayat.append({"role": "user", "content": teks, "jam": jam_sekarang()})
        tiket = buat_tiket(teks)
        if tiket:
            st.session_state.tiket.insert(0, tiket)
        st.session_state.riwayat.append({"role": "assistant", "content": balasan_bot(tiket),
                                         "jam": jam_sekarang()})
        st.rerun()

elif halaman == "Dashboard petugas":
    st.markdown("<style>.block-container {max-width: 1150px;}</style>", unsafe_allow_html=True)
    st.title("Dashboard petugas CS")
    st.caption("Semua pesan dari chatbot masuk ke sini. Keluhan ditangani petugas, dan pesan dengan "
               f"keyakinan model di bawah {AMBANG_YAKIN:.0%} diberi label akhir oleh petugas.")
    daftar = st.session_state.tiket

    if not daftar:
        st.info("Belum ada pesan masuk. Kirim pesan lewat menu **Chatbot**, "
                "atau isi dashboard dengan contoh pesan.")
        if st.button("📥 Isi dengan contoh pesan"):
            for teks in CONTOH_PESAN:
                t = buat_tiket(teks, sumber="Contoh")
                if t:
                    daftar.insert(0, t)
            st.rerun()
        st.stop()

    hitung = lambda k: sum(t["kategori"] == k for t in daftar)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total pesan", len(daftar))
    c2.metric("🔴 Keluhan", hitung("keluhan"))
    c3.metric("🟡 Perlu ditinjau", hitung("ditinjau"))
    c4.metric("🟢 Bukan keluhan", hitung("bukan"))
    c5.metric("Menunggu ditangani", sum(t["status"] == "Menunggu" for t in daftar))

    kiri, kanan = st.columns([1.15, 2], gap="large")
    with kiri:
        filter_ = st.segmented_control("Tampilkan", ["Semua", "Keluhan", "Ditinjau", "Bukan"],
                                       default="Semua")
        peta = {"Keluhan": "keluhan", "Ditinjau": "ditinjau", "Bukan": "bukan"}
        tampil = [t for t in daftar if filter_ in (None, "Semua") or t["kategori"] == peta[filter_]]
        if not tampil:
            st.caption("Tidak ada pesan pada kategori ini.")
        with st.container(height=460 if len(tampil) > 6 else "content", border=False, key="daftar"):
            for t in tampil:
                ikon = KATEGORI[t["kategori"]][3]
                selesai = " ✓" if t["status"] == "Selesai" and t["kategori"] != "bukan" else ""
                potong = t["teks"] if len(t["teks"]) <= 42 else t["teks"][:42] + "…"
                if st.button(f"{ikon} {t['id']}{selesai}  \n{potong}", key=f"t_{t['id']}",
                             width="stretch",
                             type="primary" if st.session_state.get("pilih") == t["id"] else "secondary"):
                    st.session_state.pilih = t["id"]
                    st.rerun()

    with kanan:
        t = next((x for x in daftar if x["id"] == st.session_state.get("pilih")), daftar[0])
        nama, kelas, warna, _, _ = KATEGORI[t["kategori"]]
        s_kelas = "s-tunggu" if t["status"] == "Menunggu" else "s-selesai"
        akhir = t["label_akhir"].replace("_", " ") if t["label_akhir"] else "belum ditentukan"
        st.markdown(
            "<div class='kartu'>"
            f"<div class='kartu-atas'><div><span class='kartu-id'>{t['id']}</span> "
            f"<span class='badge {kelas}' style='margin-left:8px'>{nama}</span>"
            f"<span class='status {s_kelas}'>{t['status']}</span></div>"
            f"<div class='kartu-jam'>{t['sumber']} · {t['jam']}</div></div>"
            "<div class='label-kecil'>Pesan pelanggan</div>"
            f"<div class='pesan-pelanggan'>{html.escape(t['teks'])}</div>"
            "<div class='label-kecil'>Hasil model (TF-IDF + SVM)</div>"
            f"<div style='font-size:0.9rem;color:#1F2937'>Prediksi <b>{t['prediksi'].replace('_', ' ')}</b>"
            f" · keyakinan <b>{t['keyakinan']:.0%}</b> (ambang {AMBANG_YAKIN:.0%})</div>"
            f"<div class='bar'><div style='width:{t['keyakinan']:.0%};background:{warna}'></div></div>"
            f"<div class='label-kecil' style='margin-top:12px'>Label akhir: <b>{akhir}</b></div>"
            "</div>", unsafe_allow_html=True)
        st.write("")

        if t["kategori"] == "ditinjau" and t["status"] == "Menunggu":
            st.markdown("**Model kurang yakin. Tetapkan label akhir:**")
            b1, b2 = st.columns(2)
            if b1.button("🔴 Ini keluhan", width="stretch"):
                t["label_akhir"], t["status"] = "keluhan", "Selesai"
                st.rerun()
            if b2.button("🟢 Bukan keluhan", width="stretch"):
                t["label_akhir"], t["status"] = "bukan_keluhan", "Selesai"
                st.rerun()
        elif t["kategori"] == "keluhan" and t["status"] == "Menunggu":
            b1, b2 = st.columns(2)
            if b1.button("✅ Tandai selesai ditangani", width="stretch"):
                t["status"] = "Selesai"
                st.rerun()
            if b2.button("↩️ Koreksi: bukan keluhan", width="stretch"):
                t["label_akhir"], t["status"] = "bukan_keluhan", "Selesai"
                st.rerun()
        else:
            st.success("Pesan ini sudah selesai.", icon="✅")

        st.write("")
        tabel = pd.DataFrame(daftar)[["id", "jam", "sumber", "teks", "prediksi", "keyakinan",
                                      "label_akhir", "status"]]
        st.download_button("⬇️ Unduh semua pesan + label petugas (CSV)",
                           tabel.to_csv(index=False).encode("utf-8"),
                           "pesan_dan_label_petugas.csv", "text/csv", width="stretch")
        st.caption("Label dari petugas bisa dipakai sebagai data tambahan untuk melatih ulang model.")

elif halaman == "Uji banyak ulasan (CSV)":
    st.title("Klasifikasi banyak ulasan sekaligus")
    st.write("Unggah file CSV yang memiliki kolom **ulasan**.")
    file = st.file_uploader("File CSV", type="csv")
    if file:
        data = pd.read_csv(file)
        if "ulasan" not in data.columns:
            st.error("Kolom 'ulasan' tidak ditemukan di file.")
        else:
            with st.spinner("Memproses..."):
                hasil = [klasifikasi(t) for t in data["ulasan"].astype(str)]
            data["prediksi"] = [h[0] or "tidak dikenali" for h in hasil]
            data["keyakinan"] = [round(h[1], 3) for h in hasil]
            c1, c2, c3 = st.columns(3)
            c1.metric("Total ulasan", len(data))
            c2.metric("Keluhan", int((data["prediksi"] == "keluhan").sum()))
            c3.metric("Bukan keluhan", int((data["prediksi"] == "bukan_keluhan").sum()))
            st.dataframe(data, width="stretch")
            st.download_button("⬇️ Unduh hasil", data.to_csv(index=False).encode("utf-8"),
                               "hasil_klasifikasi.csv", "text/csv")

else:
    st.title("Tentang model")
    r = muat_ringkasan()
    st.write(f"Model terbaik: **{r['model']}**, dipilih dari perbandingan 4 model "
             "dengan 5-fold cross-validation (F1-macro tertinggi).")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Akurasi", f"{r['uji_akurasi']:.1%}")
    c2.metric("Precision", f"{r['uji_precision_macro']:.1%}")
    c3.metric("Recall", f"{r['uji_recall_macro']:.1%}")
    c4.metric("F1-macro", f"{r['uji_f1_macro']:.1%}")
    st.caption("Diukur pada 20% data uji yang tidak dipakai saat training.")
    st.image("hasil/grafik_perbandingan_model.png")
    st.image("hasil/confusion_matrix_terbaik.png", width=420)
    st.subheader("Tabel perbandingan")
    st.dataframe(pd.read_csv("hasil/perbandingan_model.csv"), width="stretch")
    st.subheader("Alur sistem")
    st.markdown(
        "1. **Data**: 1.819 ulasan Shopee & Tokopedia dari Google Play Store, dilabeli manual\n"
        "2. **Preprocessing**: case folding, cleaning, tokenisasi, normalisasi slang, "
        "stopword removal, stemming (Sastrawi)\n"
        "3. **Ekstraksi fitur**: TF-IDF (unigram + bigram)\n"
        "4. **Klasifikasi**: Naive Bayes dan SVM, dengan/tanpa SMOTE\n"
        f"5. **Chatbot**: jika keyakinan model di bawah {AMBANG_YAKIN:.0%}, pesan diteruskan "
        "ke petugas untuk ditinjau manual (mengadaptasi Aditama & Wicaksono, IJECE 2025)\n"
        "6. **Dashboard petugas**: keluhan dan pesan yang perlu ditinjau masuk antrean petugas; "
        "label akhir dari petugas dapat diunduh sebagai data latih tambahan")
