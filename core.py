"""
core.py - logika data + model untuk dashboard SI UYUH (tanpa Streamlit, bisa dites sendiri).

Isi:
  - load_model / predict_proba / summarize : prediksi ML (model.pkl dari train_model.py)
  - load_sim_csv / sim_window / add_times  : mode simulasi dari CSV
  - SerialSource                           : mode live, baca Serial dari ESP32, prediksi, kirim balik ke ESP32

Format baris Serial dari firmware (tanpa sensor EMG):
  bpm,gsr_adc,gsr,suhu,signal_ok
(Format lama 8 kolom dengan EMG tetap diterima; kolom EMG diabaikan.)
Balasan ke ESP32 (untuk LED/buzzer/OLED):
  PRED,<indeks_kelas>,<confidence>\n      indeks mengikuti urutan KELAS di bawah
"""
from __future__ import annotations

import collections
import csv
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# Urutan = indeks kelas yang dikirim ke ESP32 lewat "PRED,<indeks>,<conf>".
# Firmware harus memakai urutan yang sama: 0 normal (LED hijau), 1 stres ringan (LED kuning),
# 2 stres berat (LED merah + buzzer).
KELAS = ["normal", "stres_ringan", "stres_berat"]
STATE_LEVEL = {
    "normal": "low",
    "stres_ringan": "mid",
    "stres_berat": "high",
}
LEVEL_VALUE = {"low": 15, "mid": 50, "high": 85}   # untuk skor stres 0-100 dari peluang kelas

COLS = ["bpm", "gsr_adc", "gsr", "suhu", "signal_ok"]
FITUR_DEFAULT = ["bpm", "gsr", "suhu"]
# Kolom file dataset asli hasil rekaman (kompatibel dengan train_model.py)
REC_COLS = ["timestamp", "subject", "bpm", "gsr_adc", "gsr", "suhu", "signal_ok", "status", "level"]

# ---- Mode "relatif": fitur dihitung terhadap kalibrasi orang itu sendiri, per jendela waktu ----
# Alasan: angka dasar tiap orang berbeda jauh (BPM normal si A bisa lebih tinggi dari BPM stres si B),
# jadi model belajar dari KENAIKAN terhadap kondisi santai orang itu, bukan dari angka mentah.
SINYAL_RELATIF = ["bpm", "gsr"]   # suhu tidak dipakai: berubah karena waktu/pemasangan, bukan stres
WIN_ROWS = 80                     # 80 baris = 20 detik pada 4 baris/detik
STEP_ROWS = 40                    # jendela digeser 10 detik saat training
KALIB_ROWS = 240                  # 60 detik kondisi santai untuk kalibrasi
HALUS_ROWS = 80                   # prediksi dirata-rata 20 detik terakhir (~3 jendela saat evaluasi)
GSR_OFFSET = 5.0                  # supaya rasio GSR tidak meledak saat baseline GSR mendekati 0
FITUR_RELATIF = [f"r_{c}_{s}" for c in SINYAL_RELATIF for s in ("mean", "med", "std", "slope")]


def hitung_baseline(frame: pd.DataFrame) -> dict:
    """Nilai dasar (median) bpm & gsr dari data kalibrasi kondisi santai."""
    return {c: float(frame[c].median()) for c in SINYAL_RELATIF}


def sinyal_rasio(frame: pd.DataFrame, baseline: dict) -> dict:
    """Kenaikan relatif terhadap kalibrasi: 0.10 = 10% di atas kondisi santai."""
    return {
        "bpm": frame["bpm"].astype(float) / float(baseline["bpm"]) - 1.0,
        "gsr": (frame["gsr"].astype(float) + GSR_OFFSET) / (float(baseline["gsr"]) + GSR_OFFSET) - 1.0,
    }


def fitur_relatif(frame: pd.DataFrame, baseline: dict, win=WIN_ROWS, min_periods=40) -> pd.DataFrame:
    """Untuk tiap baris: rata-rata, median, simpangan baku, dan kemiringan (naik/turun) dari
    kenaikan relatif terhadap baseline selama `win` baris terakhir. Sejajar dengan baris `frame`."""
    out = pd.DataFrame(index=frame.index)
    t = pd.Series(np.arange(len(frame), dtype=float), index=frame.index)
    r = lambda s: s.rolling(win, min_periods=min(min_periods, win))
    mt, mtt = r(t).mean(), r(t * t).mean()
    var_t = mtt - mt * mt
    for c, v in sinyal_rasio(frame, baseline).items():
        mv = r(v).mean()
        out[f"r_{c}_mean"] = mv
        out[f"r_{c}_med"] = r(v).median()
        out[f"r_{c}_std"] = r(v).std(ddof=0)
        out[f"r_{c}_slope"] = ((r(t * v).mean() - mt * mv) / var_t.where(var_t > 0)).fillna(0.0)
    return out.fillna(0.0)


class ModelBertingkat:
    """Klasifikasi BERURUTAN normal < stres_ringan < stres_berat (ordinal, Frank & Hall 2001).
    Dua model biner: P(minimal stres ringan) dan P(stres berat). Dengan `monotonic_cst`, kenaikan
    rata-rata/median BPM & GSR tidak pernah menurunkan tingkat stres yang diprediksi."""

    URUTAN = ["normal", "stres_ringan", "stres_berat"]

    def __init__(self, base):
        self.base = base

    def get_params(self, deep=True):
        return {"base": self.base}

    def set_params(self, **p):
        self.base = p.get("base", self.base)
        return self

    def fit(self, X, y):
        from sklearn.base import clone
        yi = np.array([self.URUTAN.index(v) for v in y])
        self.m1 = clone(self.base).fit(X, (yi >= 1).astype(int))
        self.m2 = clone(self.base).fit(X, (yi >= 2).astype(int))
        self.classes_ = np.array(self.URUTAN)
        return self

    def predict_proba(self, X):
        p1 = self.m1.predict_proba(X)[:, 1]
        p2 = np.minimum(self.m2.predict_proba(X)[:, 1], p1)
        return np.c_[1 - p1, p1 - p2, p2]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def monoton_cst(fitur):
    """+1 untuk fitur level (mean/median): makin naik, tingkat stres tidak boleh turun."""
    return [1 if f.endswith(("_mean", "_med")) else 0 for f in fitur]


def butuh_kalibrasi(bundle) -> bool:
    return bool(bundle) and bundle.get("mode") == "relatif"


# ------------------------------------------------------------------ model
def load_model(path):
    """Muat model.pkl (dict: model, fitur, kelas). Kembalikan None kalau file tidak ada."""
    import joblib

    p = Path(path)
    if not p.exists():
        return None
    bundle = joblib.load(p)
    m = bundle["model"]
    est = m.steps[-1][1] if hasattr(m, "steps") else m
    bundle["nama"] = {
        "RandomForestClassifier": "Random Forest",
        "KNeighborsClassifier": "KNN",
        "SVC": "SVM",
        "LogisticRegression": "Regresi Logistik",
        "HistGradientBoostingClassifier": "Gradient Boosting",
        "ModelBertingkat": "Gradient Boosting bertingkat",
    }.get(type(est).__name__, type(est).__name__)
    bundle.setdefault("fitur", FITUR_DEFAULT)
    return bundle


def predict_proba(bundle, frame: pd.DataFrame, baseline: dict | None = None):
    """frame harus punya kolom bpm, gsr, suhu (urut waktu). Return (matriks peluang, daftar kelas).
    Model mode "relatif" butuh `baseline` dari kalibrasi; tanpa itu muncul ValueError."""
    if butuh_kalibrasi(bundle):
        if not baseline:
            raise ValueError("Model ini butuh kalibrasi 60 detik kondisi santai dulu.")
        X = fitur_relatif(frame.reset_index(drop=True), baseline, bundle.get("win", WIN_ROWS))[bundle["fitur"]]
    else:
        X = frame[bundle["fitur"]]
    P = bundle["model"].predict_proba(X)
    return P, [str(c) for c in bundle["model"].classes_]


def sesuaikan_kepekaan(P, classes, kepekaan=1.0):
    """Kalikan peluang kelas stres dengan `kepekaan`, lalu normalkan lagi tiap baris."""
    w = np.array([1.0 if STATE_LEVEL.get(str(c)) == "low" else float(kepekaan) for c in classes])
    Q = np.asarray(P, dtype=float) * w
    s = Q.sum(axis=-1, keepdims=True)
    return np.divide(Q, s, out=np.zeros_like(Q), where=s > 0)


def summarize(P, classes, k=8, kepekaan=1.0):
    """Haluskan prediksi: rata-rata peluang k pembacaan terakhir (supaya label tidak berkedip).

    kepekaan > 1 membuat kelas stres lebih mudah tercapai: peluang stres_ringan dan stres_berat
    dikali `kepekaan` lalu dinormalkan lagi (penyesuaian ambang keputusan pada output model ML,
    bukan aturan if-else pada nilai sensor). kepekaan = 1 berarti keputusan asli model.
    """
    mean = sesuaikan_kepekaan(np.asarray(P)[-k:].mean(axis=0), classes, kepekaan)
    probs = {c: float(p) for c, p in zip(classes, mean)}
    state = max(probs, key=probs.get)
    score = int(round(sum(probs[c] * LEVEL_VALUE[STATE_LEVEL.get(c, "mid")] for c in probs)))
    return dict(
        state=state,
        conf=probs[state],
        probs=probs,
        level=STATE_LEVEL.get(state, "mid"),
        score=score,
    )


# ------------------------------------------------------------------ simulasi
def load_sim_csv(path):
    df = pd.read_csv(path)
    need = FITUR_DEFAULT + ["signal_ok"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"CSV simulasi kekurangan kolom: {missing}")
    return df


def sim_window(df: pd.DataFrame, pos: int, n: int) -> pd.DataFrame:
    """n baris yang berakhir di posisi pos (berputar kembali ke awal kalau CSV habis)."""
    idx = [(pos - n + 1 + i) % len(df) for i in range(n)]
    return df.iloc[idx].reset_index(drop=True)


def add_times(frame: pd.DataFrame, now: datetime | None = None, step: float = 0.25) -> pd.DataFrame:
    """Beri kolom Waktu: baris terakhir = sekarang, mundur tiap `step` detik."""
    now = now or datetime.now()
    n = len(frame)
    out = frame.copy()
    out["Waktu"] = [now - timedelta(seconds=step * (n - 1 - i)) for i in range(n)]
    return out


def simpan_baseline(path, base: dict):
    """Simpan hasil kalibrasi terakhir per subjek ke JSON (supaya tidak perlu kalibrasi ulang)."""
    import json
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    semua = {}
    if p.exists():
        try:
            semua = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            semua = {}
    semua[base.get("subject", "P1")] = base
    p.write_text(json.dumps(semua, indent=2), encoding="utf-8")


def muat_baseline(path) -> dict:
    import json
    p = Path(path)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


# ------------------------------------------------------------------ live (Serial)
class SerialSource:
    """
    Thread latar belakang: baca Serial dari ESP32, simpan di deque, prediksi tiap baris,
    lalu kirim hasilnya balik ke ESP32 ("PRED,idx,conf").
    Berjalan terus walau dashboard di-refresh, dan otomatis mencoba menyambung ulang.
    """

    def __init__(self, port, baud=115200, bundle=None, maxlen=1200, smooth_k=8):
        self.port, self.baud, self.bundle, self.smooth_k = port, baud, bundle, smooth_k
        if butuh_kalibrasi(bundle):
            self.smooth_k = int(bundle.get("halus_rows", smooth_k))
        self.kepekaan = 1.0                  # diatur dari slider dashboard
        self.rows = collections.deque(maxlen=maxlen)
        self.lock = threading.Lock()
        self.connected = False
        self.error = None
        self.last_pred = None
        self.rec = None                      # sesi rekam dataset yang sedang berjalan
        self.rec_lock = threading.Lock()
        self.baseline = None                 # hasil kalibrasi (dict bpm, gsr) untuk model mode relatif
        self.kalib = None                    # sesi kalibrasi yang sedang berjalan
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # -- parsing satu baris (dipisah supaya mudah dites tanpa hardware)
    @staticmethod
    def parse_line(line: str):
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("bpm"):
            return None
        parts = line.split(",")
        if len(parts) == 8:   # format lama dengan EMG: bpm,gsr_adc,gsr,suhu,semg_adc,semg,emg_rms,signal_ok
            parts = parts[:4] + parts[7:]
        if len(parts) != len(COLS):
            return None
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            return None
        row = dict(zip(COLS, vals))
        row["signal_ok"] = int(row["signal_ok"])
        row["Waktu"] = datetime.now()
        return row

    def handle_line(self, line: str, ser=None):
        row = self.parse_line(line)
        if row is None:
            return None
        with self.lock:
            self.rows.append(row)
            recent = pd.DataFrame(list(self.rows)[-(self.smooth_k * 2 + WIN_ROWS):])
        self._record(row)
        self._kalib_tambah(row)   # simpan ke CSV di thread ini, jadi tidak ada baris yang terlewat saat dashboard refresh
        if row["signal_ok"] != 1:
            # Sinyal tidak valid ~2 detik berturut-turut (jari lepas, BPM/suhu hilang):
            # kirim PRED,-1 sekali supaya LED dan buzzer di ESP32 langsung mati.
            self._invalid_run = getattr(self, "_invalid_run", 0) + 1
            if ser is not None and self._invalid_run == 8:
                try:
                    ser.write(b"PRED,-1,0\n")
                except Exception:
                    pass
        else:
            self._invalid_run = 0
        siap = self.bundle is not None and (not butuh_kalibrasi(self.bundle) or self.baseline)
        if siap and row["signal_ok"] == 1:
            good = recent[recent["signal_ok"] == 1]
            if len(good):
                P, classes = predict_proba(self.bundle, good, self.baseline)
                s = summarize(P, classes, self.smooth_k, getattr(self, "kepekaan", 1.0))
                self.last_pred = s
                if ser is not None and s["state"] in KELAS:
                    try:
                        ser.write(f"PRED,{KELAS.index(s['state'])},{s['conf']:.2f}\n".encode())
                    except Exception:
                        pass
        return row

    def _run(self):
        try:
            import serial  # pyserial
        except ImportError:
            self.error = "pyserial belum terpasang (pip install pyserial)"
            return
        while not self._stop:
            try:
                ser = serial.Serial(self.port, self.baud, timeout=1)
                self.connected, self.error = True, None
                time.sleep(2)  # ESP32 reset saat port dibuka
                while not self._stop:
                    raw = ser.readline().decode(errors="ignore")
                    self.handle_line(raw, ser)
            except Exception as e:  # port salah / kabel dicabut -> coba lagi
                self.connected = False
                self.error = str(e)
                time.sleep(2)

    # -- rekam dataset berlabel -------------------------------------------------
    def start_recording(self, path, label, subject, skip_s=3.0):
        """Mulai simpan semua pembacaan ke CSV (append). `skip_s` detik pertama dibuang
        (transisi dari kondisi sebelumnya). Baris dengan signal_ok=0 tetap disimpan dan ditandai."""
        if label not in KELAS:
            raise ValueError(f"label harus salah satu dari {KELAS}")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        is_new = (not path.exists()) or path.stat().st_size == 0
        f = open(path, "a", newline="", encoding="utf-8")
        w = csv.writer(f)
        if is_new:
            w.writerow(REC_COLS)
        with self.rec_lock:
            self._close_rec()
            self.rec = dict(f=f, w=w, label=label, subject=(subject or "P1").strip() or "P1",
                            t0=time.time(), skip=skip_s, n=0, path=str(path))

    def stop_recording(self):
        with self.rec_lock:
            n = self.rec["n"] if self.rec else 0
            self._close_rec()
        return n

    def _close_rec(self):
        if self.rec:
            try:
                self.rec["f"].close()
            except Exception:
                pass
            self.rec = None

    def recording_info(self):
        with self.rec_lock:
            r = self.rec
            return None if r is None else dict(label=r["label"], subject=r["subject"], n=r["n"], path=r["path"])

    def _record(self, row):
        with self.rec_lock:
            r = self.rec
            if r is None or time.time() - r["t0"] < r["skip"]:
                return
            r["w"].writerow([
                row["Waktu"].strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], r["subject"],
                int(row["bpm"]), int(row["gsr_adc"]), row["gsr"], row["suhu"],
                int(row["signal_ok"]), r["label"], STATE_LEVEL[r["label"]],
            ])
            r["f"].flush()
            r["n"] += 1

    # -- kalibrasi 60 detik kondisi santai (untuk model mode relatif) ----------------
    def start_kalibrasi(self, subject="P1", path=None, n_rows=KALIB_ROWS):
        with self.rec_lock:
            self.kalib = dict(rows=[], n_target=n_rows, subject=(subject or "P1").strip() or "P1",
                              path=str(path) if path else None, t0=time.time())

    def batal_kalibrasi(self):
        with self.rec_lock:
            self.kalib = None

    def kalibrasi_info(self):
        with self.rec_lock:
            k = self.kalib
            return None if k is None else dict(n=len(k["rows"]), target=k["n_target"], subject=k["subject"])

    def _kalib_tambah(self, row):
        with self.rec_lock:
            k = self.kalib
            if k is None or row["signal_ok"] != 1 or time.time() - k["t0"] < 3:   # 3 detik pertama dibuang
                return
            k["rows"].append(row)
            if len(k["rows"]) < k["n_target"]:
                return
            base = hitung_baseline(pd.DataFrame(k["rows"]))
            base.update(subject=k["subject"], waktu=datetime.now().strftime("%Y-%m-%d %H:%M"))
            self.baseline = base
            self.kalib = None
            if k["path"]:
                simpan_baseline(k["path"], base)

    def snapshot(self, n=60) -> pd.DataFrame:
        with self.lock:
            data = list(self.rows)[-n:]
        if not data:
            return pd.DataFrame(columns=COLS + ["Waktu"])
        return pd.DataFrame(data)

    def stop(self):
        self._stop = True
