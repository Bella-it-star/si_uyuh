"""
Training model SI UYUH: klasifikasi 3 kondisi (normal, stres_ringan, stres_berat).

Cara kerja (mode "relatif"):
  1. Kalibrasi per orang: median bpm & gsr dari SEMUA rekaman Normal orang itu = nilai dasar (baseline).
     Saat dipakai live, nilai dasar ini diganti kalibrasi 60 detik kondisi santai di dashboard.
     (60 detik pertama sesi normal sering belum santai: BPM masih tinggi setelah pemasangan sensor,
     sehingga median seluruh sesi normal lebih mewakili kondisi santai.)
  2. Fitur = kenaikan relatif bpm & gsr terhadap baseline (0.10 = 10% di atas santai), diringkas per
     jendela 20 detik (rata-rata, median, simpangan baku, kemiringan). Suhu tidak dipakai.
  3. Evaluasi utama = Leave-One-Subject-Out (latih tanpa 1 orang, uji pada orang itu), tanpa dan
     dengan penghalusan (rata-rata peluang 3 jendela berurutan, seperti dashboard menghaluskan prediksi).
     Split acak 80/20 juga dihitung (sesuai panduan), tapi angkanya terlalu optimistis karena
     jendela yang berdekatan waktunya mirip.

Jalankan:  python train_model.py data_asli/dataset_asli.csv
Butuh: pandas scikit-learn matplotlib joblib
"""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)

import core

CSV = sys.argv[1] if len(sys.argv) > 1 else "data_asli/dataset_asli.csv"
LABEL = "status"
KELAS = list(core.KELAS)
FITUR = list(core.FITUR_RELATIF)
WIN, STEP, KALIB = core.WIN_ROWS, core.STEP_ROWS, core.KALIB_ROWS
print(f"Dataset: {CSV}")

# 1. Muat & bersihkan (buang sinyal rusak, BPM di luar 50-150, GSR mentok 0/100)
df = pd.read_csv(CSV, parse_dates=["timestamp"])
print(f"Baris awal: {len(df)}")
df = df[(df["signal_ok"] == 1) & df["bpm"].between(50, 150) & (df["gsr_adc"] > 0)
        & df["gsr"].between(0, 100, inclusive="neither")].dropna(subset=["bpm", "gsr", LABEL])
df = df.sort_values(["subject", "timestamp"]).reset_index(drop=True)
print(f"Setelah dibersihkan: {len(df)}")

# Sesi = rekaman berurutan dengan label sama (jeda > 5 detik = sesi baru)
baru = ((df[LABEL] != df[LABEL].shift()) | (df["subject"] != df["subject"].shift())
        | (df["timestamp"].diff().dt.total_seconds() > 5))
df["sesi"] = baru.cumsum()

# 2. Kalibrasi per subjek = median seluruh rekaman normal orang itu
baseline, dipakai = {}, []
for subj, g in df.groupby("subject"):
    n = g[g[LABEL] == "normal"]
    if len(n) < KALIB // 2:
        print(f"  {subj}: dilewati (data normal kurang dari 30 detik untuk kalibrasi)")
        continue
    baseline[subj] = core.hitung_baseline(n)
    dipakai.append(g)
df = pd.concat(dipakai)
print("Baseline kalibrasi per subjek (median rekaman normal):")
print(pd.DataFrame(baseline).T.round(1).to_string(), "\n")

# 3. Fitur per jendela 20 detik, digeser 10 detik, di dalam satu sesi saja
jendela = []
for _, g in df.groupby("sesi"):
    if len(g) < WIN:
        continue
    subj = g["subject"].iloc[0]
    f = core.fitur_relatif(g.reset_index(drop=True), baseline[subj], WIN, min_periods=WIN)
    pilih = list(range(WIN - 1, len(g), STEP))
    w = f.iloc[pilih].copy()
    w["subject"], w[LABEL], w["sesi"] = subj, g[LABEL].iloc[0], g["sesi"].iloc[0]
    jendela.append(w)
W = pd.concat(jendela, ignore_index=True)
print(f"Jumlah jendela 20 detik: {len(W)}")
print(W.groupby(["subject", LABEL]).size().unstack(fill_value=0).to_string(), "\n")

kurang = [k for k in KELAS if (W[LABEL] == k).sum() < 10]
if kurang:
    print("Dataset belum lengkap. Kelas yang belum ada / terlalu sedikit:", kurang)
    print("Rekam dulu kelas tersebut lewat dashboard (sidebar > Rekam dataset), lalu jalankan lagi.")
    sys.exit(1)

X, y = W[FITUR], W[LABEL]


def model_baru():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                               class_weight="balanced", random_state=42),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25)),
        "SVM": make_pipeline(StandardScaler(), SVC(C=1, class_weight="balanced",
                                                   probability=True, random_state=42)),
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "GradientBoosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                           class_weight="balanced", random_state=42),
        # urutan normal < ringan < berat + monoton: kenaikan BPM/GSR tidak pernah menurunkan tingkat stres
        "GB_bertingkat": core.ModelBertingkat(HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, class_weight="balanced",
            monotonic_cst=core.monoton_cst(FITUR), random_state=42)),
    }


def haluskan(P, sesi, k=3):
    """Rata-rata peluang k jendela terakhir di sesi yang sama (seperti penghalusan di dashboard)."""
    return pd.DataFrame(P).groupby(np.asarray(sesi)).transform(
        lambda x: x.rolling(k, min_periods=1).mean()).values


# 4a. Split acak 80/20 (sesuai panduan; cenderung terlalu bagus)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
hasil80 = {}
for nama, m in model_baru().items():
    p = m.fit(Xtr, ytr).predict(Xte)
    pr, rc, f1, _ = precision_recall_fscore_support(yte, p, average="macro", zero_division=0)
    hasil80[nama] = dict(acc=accuracy_score(yte, p), prec=pr, rec=rc, f1=f1)

# 4b. Leave-One-Subject-Out: hanya subjek yang punya minimal 2 kelas yang dijadikan data uji
UJI = [s for s, g in W.groupby("subject") if g[LABEL].nunique() >= 2]
LOSO_OK = len(UJI) >= 2
hasilLOSO = {n: [] for n in model_baru()}
gabung = {n: dict(t=[], p=[], ph=[], s=[]) for n in model_baru()}   # prediksi LOSO semua subjek digabung
for subj in (UJI if LOSO_OK else []):
    tr, te = W["subject"] != subj, W["subject"] == subj
    for nama, m in model_baru().items():
        m.fit(X[tr], y[tr])
        P = m.predict_proba(X[te])
        p = m.classes_[P.argmax(1)]
        ph = m.classes_[haluskan(P, W.loc[te, "sesi"]).argmax(1)]
        hasilLOSO[nama].append(f1_score(y[te], p, average="macro"))
        gabung[nama]["t"] += list(y[te]); gabung[nama]["p"] += list(p); gabung[nama]["ph"] += list(ph)
        gabung[nama]["s"] += [subj] * int(te.sum())
if not LOSO_OK:
    print("Kurang dari 2 subjek lengkap -> uji per subjek (LOSO) dilewati.\n")

tabel = pd.DataFrame({
    "acc_80/20": {n: v["acc"] for n, v in hasil80.items()},
    "prec_80/20": {n: v["prec"] for n, v in hasil80.items()},
    "recall_80/20": {n: v["rec"] for n, v in hasil80.items()},
    "F1_80/20": {n: v["f1"] for n, v in hasil80.items()},
    "F1_LOSO_rata2": {n: (np.mean(v) if v else np.nan) for n, v in hasilLOSO.items()},
    "F1_LOSO_min": {n: (np.min(v) if v else np.nan) for n, v in hasilLOSO.items()},
}).round(3)
if LOSO_OK:
    for kol, key in (("", "p"), ("_halus", "ph")):
        for n, g in gabung.items():
            pr, rc, f1, _ = precision_recall_fscore_support(g["t"], g[key], average="macro", zero_division=0)
            tabel.loc[n, f"acc_LOSO{kol}"] = round(accuracy_score(g["t"], g[key]), 3)
            tabel.loc[n, f"prec_LOSO{kol}"] = round(pr, 3)
            tabel.loc[n, f"recall_LOSO{kol}"] = round(rc, 3)
            tabel.loc[n, f"F1_LOSO{kol}"] = round(f1, 3)
print(tabel.to_string(), "\n")
print("(Tebakan acak untuk 3 kelas = F1 sekitar 0.33)\n")
tabel.to_csv("hasil_perbandingan_model.csv")

# 5. Model dipilih dari LOSO dengan penghalusan (paling mirip cara pakai di dashboard).
#    GB_bertingkat diutamakan bila skornya hampir sama (selisih <= 0.03) dengan yang tertinggi,
#    karena perilakunya masuk akal: makin naik BPM/GSR, tingkat stres tidak pernah turun.
if LOSO_OK:
    terbaik = tabel["F1_LOSO_halus"].idxmax()
    if tabel.loc["GB_bertingkat", "F1_LOSO_halus"] >= tabel["F1_LOSO_halus"].max() - 0.03:
        terbaik = "GB_bertingkat"
    print("Model terpilih (LOSO + penghalusan):", terbaik)
else:
    terbaik = max(hasil80, key=lambda n: hasil80[n]["f1"])
    print("Model terbaik (80/20):", terbaik)

# 6. Confusion matrix (prediksi LOSO gabungan + penghalusan, atau data uji 80/20)
if LOSO_OK:
    y_true, y_pred = gabung[terbaik]["t"], gabung[terbaik]["ph"]
    judul = "uji per subjek, dihaluskan"
else:
    y_true, y_pred = yte, model_baru()[terbaik].fit(Xtr, ytr).predict(Xte)
    judul = "data uji 20%"
print(classification_report(y_true, y_pred, labels=KELAS, zero_division=0))
cm = confusion_matrix(y_true, y_pred, labels=KELAS)
print("Confusion matrix (baris = label asli, kolom = prediksi):")
print(pd.DataFrame(cm, index=KELAS, columns=KELAS).to_string(), "\n")
if LOSO_OK:
    g = pd.DataFrame(gabung[terbaik])
    per_subjek = {}
    for subj, d in g.groupby("s"):
        pr, rc, f1, _ = precision_recall_fscore_support(d["t"], d["ph"], average="macro", zero_division=0)
        per_subjek[subj] = dict(jendela=len(d), acc=accuracy_score(d["t"], d["ph"]), prec=pr, recall=rc, F1=f1)
    print(f"Per subjek ({terbaik}, LOSO dihaluskan):")
    print(pd.DataFrame(per_subjek).T.round(3).to_string(), "\n")
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ConfusionMatrixDisplay(cm, display_labels=KELAS).plot(ax=ax, cmap="Blues", xticks_rotation=30, colorbar=False)
ax.set_title(f"Confusion matrix {terbaik} ({judul})")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150)

# 7. Latih final pada SEMUA jendela dan simpan
final = model_baru()[terbaik].fit(X, y)
joblib.dump({"model": final, "fitur": FITUR, "kelas": list(final.classes_), "mode": "relatif",
             "win": WIN, "kalib_rows": KALIB, "halus_rows": core.HALUS_ROWS}, "model.pkl")
json.dump({"model": terbaik, "mode": "relatif", "fitur": FITUR, "win_detik": WIN / 4,
           "kalibrasi_detik": KALIB / 4, "baseline_subjek": baseline},
          open("model_info.json", "w"), indent=2)
print("Tersimpan: model.pkl, confusion_matrix.png, hasil_perbandingan_model.csv, model_info.json\n")

# 8. Rata-rata kenaikan per kelas (bahan pembahasan laporan)
print("Rata-rata kenaikan relatif terhadap kalibrasi per kelas (0.10 = 10%):")
print(W.groupby(LABEL)[["r_bpm_mean", "r_gsr_mean"]].mean().round(3).to_string())
