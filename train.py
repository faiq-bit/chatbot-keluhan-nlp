"""
Training model klasifikasi keluhan pelanggan.

Alur:
1. Baca data berlabel (data/ulasan_berlabel.csv)
2. Ambil hanya label "keluhan" dan "bukan_keluhan" (label "ragu" dan "buang" tidak dipakai)
3. Preprocessing (lihat preprocessing.py)
4. Bagi data: 80% latih, 20% uji (stratified)
5. Bandingkan 4 model dengan 5-fold cross-validation pada data latih:
   - TF-IDF + Naive Bayes
   - TF-IDF + Naive Bayes + SMOTE
   - TF-IDF + SVM
   - TF-IDF + SVM + SMOTE
6. Evaluasi semua model di data uji (akurasi, precision, recall, F1, confusion matrix)
7. Model terbaik (F1-macro CV tertinggi) dilatih ulang dengan SELURUH data, lalu disimpan
   ke model/model_terbaik.joblib untuk dipakai chatbot.

Jalankan:  python train.py
"""
import json
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from preprocessing import preprocess

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
LABELS = ["keluhan", "bukan_keluhan"]

# ---------------------------------------------------------------
# 1-3. Data dan preprocessing
# ---------------------------------------------------------------
df = pd.read_csv("data/ulasan_berlabel.csv")
print("Distribusi label awal:\n", df["label"].value_counts(), "\n")
df = df[df["label"].isin(LABELS)].copy()

# Stemming Sastrawi cukup lambat (~2 menit), jadi hasil preprocessing disimpan (cache).
# Ulasan yang sudah pernah diproses tidak diproses ulang.
t0 = time.time()
try:
    cache = pd.read_csv("data/ulasan_preprocessed.csv").fillna("")
    cache = dict(zip(cache["ulasan"], cache["teks_bersih"]))
except FileNotFoundError:
    cache = {}
df["teks_bersih"] = [cache[u] if u in cache else preprocess(u) for u in df["ulasan"]]
print(f"Preprocessing selesai dalam {time.time() - t0:.1f} detik")
df = df[df["teks_bersih"].str.len() > 0]
df[["baris", "aplikasi", "rating", "ulasan", "teks_bersih", "label"]].to_csv(
    "data/ulasan_preprocessed.csv", index=False)
print(f"Data dipakai: {len(df)} ulasan\n{df['label'].value_counts()}\n")

X = df["teks_bersih"].to_numpy(dtype=object)
y = df["label"].to_numpy(dtype=object)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Data latih: {len(X_train)}, data uji: {len(X_test)}\n")


# ---------------------------------------------------------------
# 4-5. Model yang dibandingkan
# ---------------------------------------------------------------
def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def svm():
    # LinearSVC dibungkus kalibrasi supaya bisa mengeluarkan probabilitas (tingkat keyakinan)
    return CalibratedClassifierCV(LinearSVC(C=1.0, random_state=SEED), cv=5)


MODELS = {
    "Naive Bayes": Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB(alpha=0.1))]),
    "Naive Bayes + SMOTE": Pipeline([("tfidf", tfidf()), ("smote", SMOTE(random_state=SEED)),
                                     ("clf", MultinomialNB(alpha=0.1))]),
    "SVM": Pipeline([("tfidf", tfidf()), ("clf", svm())]),
    "SVM + SMOTE": Pipeline([("tfidf", tfidf()), ("smote", SMOTE(random_state=SEED)),
                             ("clf", svm())]),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {"akurasi": "accuracy", "precision": "precision_macro",
           "recall": "recall_macro", "f1": "f1_macro"}

hasil = []
for nama, model in MODELS.items():
    cv = cross_validate(model, X_train, y_train, cv=skf, scoring=scoring)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    baris = {
        "model": nama,
        "cv_akurasi": cv["test_akurasi"].mean(), "cv_f1_macro": cv["test_f1"].mean(),
        "cv_f1_std": cv["test_f1"].std(),
        "uji_akurasi": accuracy_score(y_test, pred),
        "uji_precision_macro": precision_score(y_test, pred, average="macro"),
        "uji_recall_macro": recall_score(y_test, pred, average="macro"),
        "uji_f1_macro": f1_score(y_test, pred, average="macro"),
        "uji_recall_keluhan": recall_score(y_test, pred, pos_label="keluhan"),
        "uji_recall_bukan_keluhan": recall_score(y_test, pred, pos_label="bukan_keluhan"),
    }
    hasil.append(baris)
    print(f"=== {nama} ===")
    print(f"CV 5-fold  : akurasi {baris['cv_akurasi']:.4f} | F1-macro {baris['cv_f1_macro']:.4f}"
          f" (+/- {baris['cv_f1_std']:.4f})")
    print(classification_report(y_test, pred, labels=LABELS, digits=4))
    with open(f"hasil/laporan_{nama.replace(' ', '_').replace('+', 'plus')}.txt", "w") as f:
        f.write(classification_report(y_test, pred, labels=LABELS, digits=4))
        cm = confusion_matrix(y_test, pred, labels=LABELS)
        f.write(f"\nConfusion matrix (baris = label asli, kolom = prediksi) {LABELS}:\n{cm}\n")

tabel = pd.DataFrame(hasil).sort_values("cv_f1_macro", ascending=False)
tabel.round(4).to_csv("hasil/perbandingan_model.csv", index=False)
print("\nRINGKASAN (urut F1-macro CV):\n", tabel.round(4).to_string(index=False))

terbaik = tabel.iloc[0]["model"]
print(f"\nModel terbaik: {terbaik}")

# ---------------------------------------------------------------
# 6. Grafik untuk laporan
# ---------------------------------------------------------------
BIRU, TEKS, TEKS2 = "#257de0", "#191919", "#666666"

# a) Perbandingan F1-macro di data uji
t = tabel.sort_values("uji_f1_macro")
fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
bars = ax.barh(t["model"], t["uji_f1_macro"] * 100, color=BIRU, height=0.55)
for b, v in zip(bars, t["uji_f1_macro"] * 100):
    ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center",
            color=TEKS, fontsize=9)
ax.set_xlim(0, 105)
ax.set_xlabel("F1-macro pada data uji (%)", color=TEKS2, fontsize=9)
ax.set_title("Perbandingan model", color=TEKS, fontsize=11, loc="left")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color("#cccccc")
ax.tick_params(colors=TEKS2, labelsize=9)
ax.xaxis.grid(True, color="#eeeeee")
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("hasil/grafik_perbandingan_model.png")
plt.close(fig)

# b) Confusion matrix model terbaik
pred = MODELS[terbaik].predict(X_test)
cm = confusion_matrix(y_test, pred, labels=LABELS)
fig, ax = plt.subplots(figsize=(4.6, 3.8), dpi=150)
ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
    "biru", ["#ffffff", "#cce3fd", "#519ced", "#1757ac"]))
nama_label = ["Keluhan", "Bukan keluhan"]
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13,
                color="#ffffff" if cm[i, j] > cm.max() / 2 else TEKS)
ax.set_xticks([0, 1], nama_label)
ax.set_yticks([0, 1], nama_label)
ax.set_xlabel("Prediksi model", color=TEKS2)
ax.set_ylabel("Label asli", color=TEKS2)
ax.set_title(f"Confusion matrix: {terbaik}", color=TEKS, fontsize=10, loc="left")
ax.tick_params(colors=TEKS, labelsize=9, length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig("hasil/confusion_matrix_terbaik.png")
plt.close(fig)

# ---------------------------------------------------------------
# 7. Latih ulang model terbaik dengan seluruh data, lalu simpan
# ---------------------------------------------------------------
final = MODELS[terbaik]
final.fit(X, y)
joblib.dump({"model": final, "nama": terbaik, "labels": LABELS,
             "jumlah_data": int(len(X))}, "model/model_terbaik.joblib")
ringkas = tabel[tabel["model"] == terbaik].iloc[0].to_dict()
with open("hasil/ringkasan_model_terbaik.json", "w") as f:
    json.dump({k: (round(v, 4) if isinstance(v, float) else v) for k, v in ringkas.items()},
              f, indent=2)
print("Model disimpan ke model/model_terbaik.joblib")
