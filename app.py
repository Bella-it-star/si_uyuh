import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import assistant
import core

# =====================================================================
# STRESSSENSE: dashboard pemantauan stres (minimalis, ramah, mudah dipahami)
#
# Prinsip UX yang diterapkan:
# 1. Visibilitas status sistem  -> label "Data simulasi" + waktu pembaruan
# 2. Bahasa yang dekat dengan pengguna -> "Kamu terlihat tenang", bukan angka mentah
# 3. Jangan andalkan warna saja -> setiap status punya ikon + teks + warna
# 4. Recognition over recall    -> rentang normal selalu terlihat di tiap sensor
# 5. Hierarki visual            -> satu hal utama (kondisi stres), detail di bawahnya
# 6. Progressive disclosure     -> tabel statistik lengkap disembunyikan di expander
# 7. Hick's law                 -> hanya 4 menu, 1 aksi utama per halaman
# 8. Konsistensi                -> komponen kartu, chip, dan warna sama di semua halaman
# =====================================================================

st.set_page_config(
    page_title="Si Uyuh | IoT Monitoring",
    page_icon=":material/spa:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================
# WARNA & STATUS
# =========================
INK = "#3B3A4A"
MUTED = "#8C8A99"
BRAND = "#7A64D6"

LEVELS = {
    "low": dict(
        pill="Stres rendah", chip="good", body="#BFE3C9", leaf="#6FBF8B", tint="#EAF6EE",
        title="Kamu terlihat tenang",
        text="Detak jantung dan respons kulitmu ada di rentang yang nyaman.",
        tip="Pertahankan ritme ini. Sesekali minum air dan regangkan badan.",
    ),
    "mid": dict(
        pill="Stres sedang", chip="mid", body="#FFD9B3", leaf="#E0A15C", tint="#FFF3E4",
        title="Kamu mulai sedikit tegang",
        text="Beberapa sinyal tubuhmu mulai naik dari biasanya.",
        tip="Coba berhenti sebentar: tarik napas 4 hitungan, lalu hembuskan pelan selama 6 hitungan.",
    ),
    "high": dict(
        pill="Stres tinggi", chip="high", body="#FFC2C2", leaf="#D98A93", tint="#FDEBEC",
        title="Kamu sedang cukup tegang",
        text="Sinyal tubuhmu cukup tinggi dibanding rentang normal.",
        tip="Istirahat sejenak, tarik napas pelan beberapa kali, dan cari tempat yang lebih tenang.",
    ),
}

# Nama + teks tiap kondisi hasil prediksi model (3 kelas -> 3 warna level)
STATE_NAME = {
    "normal": "Normal",
    "stres_ringan": "Stres ringan",
    "stres_berat": "Stres berat",
}
STATE_TEXT = {
    "normal": dict(pill="Normal"),
    "stres_ringan": dict(
        pill="Stres ringan", title="Kamu mulai sedikit tegang",
        text="Detak jantung dan respons kulitmu mulai naik dari biasanya.",
    ),
    "stres_berat": dict(
        pill="Stres berat", title="Kamu sedang cukup tegang",
        text="Detak jantung dan respons kulitmu sama-sama tinggi dibanding biasanya.",
    ),
}

SENSORS = {
    "hr": dict(label="Detak jantung", col="Heart Rate", unit="bpm", fmt="{:.0f}",
               norm=(60, 100), warn=10, view=(40, 140), icon="heart", tint="#FFE1E6"),
    "gsr": dict(label="Respons kulit (GSR)", col="GSR", unit="%", fmt="{:.0f}",
                norm=(10, 60), warn=10, view=(0, 100), icon="drop", tint="#DDEBFF"),
    # DS18B20 menempel di kulit (jari/telapak/pergelangan), jadi rentangnya suhu KULIT (~30-36 °C),
    # bukan suhu badan (36-37 °C). Ubah angka ini kalau posisi sensornya berbeda.
    "temp": dict(label="Suhu kulit", col="Temperature", unit="°C", fmt="{:.1f}",
                 norm=(30.0, 36.0), warn=1.0, view=(25, 40), icon="temp", tint="#FFEBD2"),
}

# =========================
# IKON (SVG inline, garis tipis)
# =========================
ICON = {
    "heart": "<svg viewBox='0 0 24 24'><path d='M12 20.5s-7.5-4.6-9.5-9.4A5.2 5.2 0 0 1 12 6.4a5.2 5.2 0 0 1 9.5 4.7c-2 4.8-9.5 9.4-9.5 9.4z'/></svg>",
    "drop": "<svg viewBox='0 0 24 24'><path d='M12 3s6.5 6.6 6.5 11.2a6.5 6.5 0 0 1-13 0C5.5 9.6 12 3 12 3z'/></svg>",
    "temp": "<svg viewBox='0 0 24 24'><path d='M10 14.6V5a2 2 0 0 1 4 0v9.6a4 4 0 1 1-4 0z'/></svg>",
    "pulse": "<svg viewBox='0 0 24 24'><polyline points='3 12 7 12 10 4 14 20 17 12 21 12'/></svg>",
    "table": "<svg viewBox='0 0 24 24'><rect x='3' y='4' width='18' height='16' rx='2'/><path d='M3 10h18M9 4v16'/></svg>",
    "scatter": "<svg viewBox='0 0 24 24'><circle cx='8' cy='15' r='1.5'/><circle cx='12' cy='9' r='1.5'/><circle cx='17' cy='13' r='1.5'/><path d='M3 3v18h18'/></svg>",
    "chip": "<svg viewBox='0 0 24 24'><rect x='6' y='6' width='12' height='12' rx='2'/><path d='M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4'/></svg>",
    "leaf": "<svg viewBox='0 0 24 24'><path d='M5 19C5 10 11 5 20 4c0 9-5 15-13 15z'/><path d='M5 19l7-7'/></svg>",
    "list": "<svg viewBox='0 0 24 24'><path d='M8 6h12M8 12h12M8 18h12'/><circle cx='4' cy='6' r='1'/><circle cx='4' cy='12' r='1'/><circle cx='4' cy='18' r='1'/></svg>",
    "check": "<svg viewBox='0 0 24 24'><path d='M5 12.5l4.5 4.5L19 7.5'/></svg>",
    "alert": "<svg viewBox='0 0 24 24'><path d='M12 7v6M12 17h.01'/></svg>",
    "bolt": "<svg viewBox='0 0 24 24'><path d='M13 2L4 14h7l-1 8 9-12h-7z'/></svg>",
}
CHIP_ICON = {"good": ICON["check"], "mid": ICON["alert"], "high": ICON["alert"]}

NAV = {
    "Beranda": "<rect x='3' y='3' width='7' height='7' rx='2'/><rect x='14' y='3' width='7' height='7' rx='2'/><rect x='3' y='14' width='7' height='7' rx='2'/><rect x='14' y='14' width='7' height='7' rx='2'/>",
    "Sensor": "<polyline points='3 12 7 12 10 4 14 20 17 12 21 12'/>",
    "Analisis": "<line x1='5' y1='20' x2='5' y2='11'/><line x1='12' y1='20' x2='12' y2='4'/><line x1='19' y1='20' x2='19' y2='14'/>",
    "Perangkat": "<rect x='6' y='6' width='12' height='12' rx='2'/><path d='M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4'/>",
    "Asisten": "<path d='M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z'/>",
}


def icon_uri(body, color):
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
        f"stroke='{color}' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>{body}</svg>"
    )
    return 'url("data:image/svg+xml,' + quote(svg) + '")'


nav_css = ""
for i, body in enumerate(NAV.values(), start=1):
    base = '[data-testid="stSidebar"] div[role="radiogroup"] label:nth-of-type(%d)' % i
    nav_css += base + "::before{background-image:%s;}" % icon_uri(body, MUTED)
    nav_css += base + ":has(input:checked)::before{background-image:%s;}" % icon_uri(body, "#5B47C4")


# =========================
# MASKOT (berubah ekspresi sesuai tingkat stres)
# =========================
def mascot(level, size=150):
    lv = LEVELS[level]
    ink = INK
    if level == "low":
        face = (
            f'<path d="M50 82 Q58 72 66 82" stroke="{ink}" stroke-width="4" fill="none" stroke-linecap="round"/>'
            f'<path d="M94 82 Q102 72 110 82" stroke="{ink}" stroke-width="4" fill="none" stroke-linecap="round"/>'
            f'<path d="M68 102 Q80 116 92 102" stroke="{ink}" stroke-width="4" fill="none" stroke-linecap="round"/>'
        )
    elif level == "mid":
        face = (
            f'<circle cx="60" cy="82" r="5" fill="{ink}"/><circle cx="100" cy="82" r="5" fill="{ink}"/>'
            f'<path d="M70 106 L90 106" stroke="{ink}" stroke-width="4" stroke-linecap="round"/>'
        )
    else:
        face = (
            f'<circle cx="60" cy="84" r="5" fill="{ink}"/><circle cx="100" cy="84" r="5" fill="{ink}"/>'
            f'<path d="M50 70 L68 76 M110 70 L92 76" stroke="{ink}" stroke-width="3.5" stroke-linecap="round"/>'
            f'<path d="M68 113 Q80 102 92 113" stroke="{ink}" stroke-width="4" fill="none" stroke-linecap="round"/>'
            '<path d="M130 40 Q141 54 130 63 Q119 54 130 40Z" fill="#9ED8F5"/>'
        )
    return (
        f'<svg viewBox="0 -8 160 156" width="{size}" height="{size}" role="img" '
        f'aria-label="Maskot dengan ekspresi: {lv["pill"]}">'
        f'<path d="M80 18 C122 18 148 48 148 86 C148 122 120 138 80 138 C40 138 12 122 12 86 C12 48 38 18 80 18Z" fill="{lv["body"]}"/>'
        f'<path d="M80 20 C80 8 90 -2 102 2 C100 14 91 20 80 20Z" fill="{lv["leaf"]}"/>'
        '<circle cx="40" cy="100" r="9" fill="#FF9FB0" opacity=".5"/>'
        '<circle cx="120" cy="100" r="9" fill="#FF9FB0" opacity=".5"/>'
        f"{face}</svg>"
    )


# =========================
# CSS
# =========================
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');

.stApp, .stApp p, .stApp label, .stApp button, .stApp li, .stApp summary {
    font-family: 'Nunito', sans-serif;
}
.stApp { background: #FBF7F2; color: #3B3A4A; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding: 2rem 2.4rem 2.5rem; max-width: 1180px; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #F0E9E0; }
.brand { display: flex; align-items: center; gap: 10px; margin: 4px 0 26px; }
.brand-name { font-weight: 800; font-size: 18px; line-height: 1.1; color: #3B3A4A; }
.brand-sub { font-size: 12px; color: #8C8A99; }

[data-testid="stSidebar"] div[role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
    display: flex; align-items: center; width: 100%;
    padding: 11px 16px; margin: 0; border-radius: 16px; cursor: pointer;
}
[data-testid="stSidebar"] div[role="radiogroup"] label::before {
    content: ""; flex: none; width: 20px; height: 20px; margin-right: 12px;
    background-repeat: no-repeat; background-size: contain; background-position: center;
}
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }
[data-testid="stSidebar"] div[role="radiogroup"] label p { color: #6b6a7c; font-size: 15px; font-weight: 600; margin: 0; }
[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: #F7F3FF; }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background: #EEE9FF; }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p { color: #5B47C4; font-weight: 800; }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:focus-visible) { outline: 2px solid #7A64D6; outline-offset: 2px; }

.side-card { background: #FFF3E4; border-radius: 18px; padding: 16px; margin-top: 200px; }
.side-card b { display: flex; align-items: center; gap: 8px; font-size: 14px; font-weight: 800; margin-bottom: 4px; }
.side-card b i { width: 8px; height: 8px; border-radius: 50%; background: #E0A15C; display: inline-block; }
.side-card span { font-size: 12.5px; line-height: 1.5; color: #6b5a45; }

/* ---------- Header ---------- */
.hdr-title { font-size: 32px; font-weight: 800; letter-spacing: -.02em; line-height: 1.15; margin: 0; }
.hdr-sub { color: #6b6a7c; font-size: 15px; margin: 6px 0 0; }
.hdr-pill {
    display: inline-flex; align-items: center; gap: 8px; background: #FFFFFF; border: 1px solid #F0E9E0;
    color: #6b6a7c; padding: 8px 14px; border-radius: 999px; font-size: 12.5px; font-weight: 700;
}
.hdr-pill i { width: 8px; height: 8px; border-radius: 50%; background: #E0A15C; display: inline-block; }

/* ---------- Kartu ---------- */
[class*="st-key-card-"] { background: #FFFFFF; border: 1px solid #F0E9E0; border-radius: 24px; padding: 22px 24px; }
.ct { display: flex; align-items: center; gap: 10px; font-size: 16px; font-weight: 800; margin-bottom: 2px; }
.sub { font-size: 13px; color: #8C8A99; margin: 0 0 6px; line-height: 1.5; }
.ico {
    width: 34px; height: 34px; border-radius: 12px; background: #F4F0FA;
    display: inline-flex; align-items: center; justify-content: center; flex: none;
}
.ico svg, .chip svg, .tip svg {
    width: 17px; height: 17px; stroke: #3B3A4A; fill: none; stroke-width: 1.8;
    stroke-linecap: round; stroke-linejoin: round;
}

/* chip status: warna + ikon + teks */
.chip { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px 5px 8px; border-radius: 999px;
    font-size: 12.5px; font-weight: 800; }
.chip svg { width: 14px; height: 14px; stroke: currentColor; stroke-width: 2.4; }
.chip-good { background: #E3F4E8; color: #2F7D52; }
.chip-mid { background: #FFEBD2; color: #9A5A18; }
.chip-high { background: #FDE0E3; color: #B73A4C; }

/* ---------- Hero ---------- */
.hero { display: flex; gap: 28px; align-items: center; flex-wrap: wrap; }
.mascot { flex: none; width: 150px; }
.mascot svg { animation: bob 3.4s ease-in-out infinite; }
@keyframes bob { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-6px); } }
@media (prefers-reduced-motion: reduce) { .mascot svg { animation: none; } }
.hero-main { flex: 1; min-width: 260px; }
.eyebrow { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 13px; font-weight: 700; color: #6b6a7c; }
.hero-title { font-size: 32px; font-weight: 800; letter-spacing: -.02em; line-height: 1.15; margin: 8px 0 6px; }
.hero-text { font-size: 15px; color: #55546a; margin: 0 0 20px; line-height: 1.55; }

.meter { position: relative; height: 12px; margin-top: 4px; }
.segs { display: flex; height: 100%; border-radius: 99px; overflow: hidden; }
.mark { position: absolute; top: 50%; width: 22px; height: 22px; border-radius: 50%; background: #fff;
    border: 4px solid #3B3A4A; transform: translate(-50%, -50%); }
.meter-lab { display: flex; font-size: 12px; font-weight: 700; color: #6b6a7c; margin-top: 10px; }
.meter-score { font-size: 13px; color: #55546a; margin-top: 6px; }
.meter-score b { font-size: 15px; }

.tip { display: flex; gap: 12px; align-items: flex-start; background: rgba(255,255,255,.75);
    border-radius: 16px; padding: 12px 16px; margin-top: 18px; font-size: 14px; line-height: 1.55; color: #3B3A4A; }
.tip svg { margin-top: 2px; flex: none; }
.fine { font-size: 12px; color: #8C8A99; line-height: 1.5; margin-top: 12px; }

/* ---------- Kartu sensor ---------- */
.sc-top { display: flex; align-items: center; gap: 10px; font-size: 14px; font-weight: 700; color: #55546a; }
.sc-val { font-size: 40px; font-weight: 800; letter-spacing: -.02em; line-height: 1; margin: 18px 0 12px; }
.sc-val small { font-size: 14px; color: #8C8A99; font-weight: 700; margin-left: 5px; letter-spacing: 0; }
.rng { margin-top: 18px; }
.rng-track { position: relative; height: 8px; border-radius: 99px; background: #F1ECF7; }
.rng-band { position: absolute; top: 0; bottom: 0; background: #BFE3C9; border-radius: 99px; }
.rng-dot { position: absolute; top: 50%; width: 16px; height: 16px; border-radius: 50%; background: #fff;
    border: 3px solid #3B3A4A; transform: translate(-50%, -50%); }
.rng-lab { display: flex; justify-content: space-between; font-size: 11.5px; color: #8C8A99; margin-top: 9px; }
.rng-lab b { color: #2F7D52; font-weight: 700; }

/* ---------- Radio pill di kartu tren ---------- */
[class*="st-key-card-trend"] div[role="radiogroup"] { gap: 8px; margin: 8px 0 4px; }
[class*="st-key-card-trend"] div[role="radiogroup"] label {
    border: 1px solid #EADFF5; background: #fff; border-radius: 999px; padding: 5px 15px; margin: 0; cursor: pointer;
}
[class*="st-key-card-trend"] div[role="radiogroup"] label > div:first-child { display: none; }
[class*="st-key-card-trend"] div[role="radiogroup"] label p { font-size: 13.5px; font-weight: 700; margin: 0; color: #6b6a7c; }
[class*="st-key-card-trend"] div[role="radiogroup"] label:has(input:checked) { background: #EEE9FF; border-color: #CFC4F5; }
[class*="st-key-card-trend"] div[role="radiogroup"] label:has(input:checked) p { color: #5B47C4; }
[class*="st-key-card-trend"] div[role="radiogroup"] label:has(input:focus-visible) { outline: 2px solid #7A64D6; outline-offset: 2px; }

/* ---------- Tabel & daftar ---------- */
.tbl-wrap { overflow: auto; max-height: 430px; margin-top: 8px; }
.tbl { width: 100%; border-collapse: collapse; font-size: 14px; }
.tbl th { text-align: left; font-weight: 700; color: #8C8A99; font-size: 12.5px; padding: 10px 12px;
    border-bottom: 1px solid #F0E9E0; position: sticky; top: 0; background: #fff; }
.tbl td { padding: 11px 12px; border-bottom: 1px solid #F7F2EC; font-variant-numeric: tabular-nums; }
.tbl td:first-child { color: #6b6a7c; }

.ins { list-style: none; padding: 0; margin: 10px 0 0; }
.ins li { display: flex; gap: 12px; align-items: flex-start; padding: 12px 0; border-bottom: 1px solid #F7F2EC;
    font-size: 14.5px; line-height: 1.55; }
.ins li:last-child { border-bottom: none; }
.ins .ico { width: 30px; height: 30px; border-radius: 10px; }

.row { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 15px 0;
    border-bottom: 1px solid #F7F2EC; font-size: 14.5px; }
.row:last-child { border-bottom: none; }
.row .k { color: #6b6a7c; }
.row .v { font-weight: 700; text-align: right; }

[data-testid="stExpander"] details { background: #fff; border: 1px solid #F0E9E0; border-radius: 20px; }
[data-testid="stExpander"] summary p { font-weight: 700; color: #3B3A4A; }

.stDownloadButton button { background: #7A64D6; border: none; border-radius: 999px; padding: .55rem 1.4rem; }
.stDownloadButton button p { color: #ffffff; font-weight: 700; }
.stDownloadButton button:hover { background: #6650C4; }

.foot { color: #8C8A99; font-size: 12.5px; margin-top: 30px; }

/* ---------- Kontrol di sidebar: label gelap, toggle jelas ---------- */
[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stToggle"] label p,
[data-testid="stSidebar"] [data-testid="stExpander"] summary p {
    color: #3B3A4A !important; opacity: 1 !important; font-weight: 700; font-size: 14px;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #6b6a7c !important; opacity: 1 !important; }
[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg { color: #6b6a7c !important; opacity: 1 !important; }
/* toggle mati = abu keunguan pekat, hidup = ungu merek */
[data-testid="stSidebar"] [data-testid="stToggle"] label[data-baseweb="checkbox"] > div:first-child {
    background-color: #B9B2CC !important; opacity: 1 !important;
}
[data-testid="stSidebar"] [data-testid="stToggle"] label[data-baseweb="checkbox"]:has(input:checked) > div:first-child {
    background-color: #7A64D6 !important;
}
[data-testid="stSidebar"] [data-testid="stToggle"] label[data-baseweb="checkbox"]:has(input:focus-visible) {
    outline: 2px solid #7A64D6; outline-offset: 3px; border-radius: 999px;
}
/* kolom isian di sidebar */
[data-testid="stSidebar"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-baseweb="select"] > div { background: #FFFFFF !important; border: 1px solid #E3DCEF !important; }
[data-testid="stSidebar"] input { color: #3B3A4A !important; -webkit-text-fill-color: #3B3A4A !important; }
"""

st.markdown(f"<style>{CSS}{nav_css}</style>", unsafe_allow_html=True)

# =========================
# HELPER
# =========================
def H(html):
    """Render HTML satu baris (hindari blok kode Markdown akibat indentasi)."""
    flat = " ".join(line.strip() for line in html.strip().splitlines())
    st.markdown(flat, unsafe_allow_html=True)


def sensor_status(sk, value):
    cfg = SENSORS[sk]
    lo, hi = cfg["norm"]
    if lo <= value <= hi:
        text, kind = "Normal", "good"
    elif value > hi:
        text, kind = ("Agak tinggi", "mid") if value <= hi + cfg["warn"] else ("Tinggi", "high")
    else:
        text, kind = ("Agak rendah", "mid") if value >= lo - cfg["warn"] else ("Rendah", "high")
    if "words" in cfg and value >= lo:
        text = cfg["words"][kind]
    return text, kind


def chip(text, kind):
    return f'<span class="chip chip-{kind}">{CHIP_ICON[kind]}{text}</span>'


def sensor_card(key, sk, value, label=None):
    cfg = SENSORS[sk]
    status, kind = sensor_status(sk, value)
    vmin, vmax = cfg["view"]
    lo, hi = cfg["norm"]
    span = vmax - vmin
    band_left = (lo - vmin) / span * 100
    band_w = (hi - lo) / span * 100
    dot = float(np.clip((value - vmin) / span * 100, 3, 97))
    with st.container(key=key):
        H(
            f"""
            <div>
              <div class="sc-top"><span class="ico" style="background:{cfg['tint']}">{ICON[cfg['icon']]}</span>{label or cfg['label']}</div>
              <div class="sc-val">{cfg['fmt'].format(value)}<small>{cfg['unit']}</small></div>
              {chip(status, kind)}
              <div class="rng">
                <div class="rng-track">
                  <div class="rng-band" style="left:{band_left:.1f}%;width:{band_w:.1f}%"></div>
                  <div class="rng-dot" style="left:{dot:.1f}%"></div>
                </div>
                <div class="rng-lab"><span>{vmin}</span><b>Normal {lo}–{hi}</b><span>{vmax}</span></div>
              </div>
            </div>
            """
        )


def html_table(frame):
    head = "".join(f"<th>{c}</th>" for c in frame.columns)
    rows = "".join(
        "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>"
        for row in frame.itertuples(index=False)
    )
    return f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


def base_layout(fig, height):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=0, r=0, t=10, b=0),
        font=dict(family="Nunito, sans-serif", size=12, color=MUTED),
        showlegend=False,
        dragmode=False,
    )
    return fig


CHART_CFG = {"displayModeBar": False}

def _detect_default_port(fallback="COM3"):
    try:
        from serial.tools import list_ports
        ports = list(list_ports.comports())
        for p in ports:
            info = f"{p.description} {p.manufacturer or ''}".lower()
            if any(k in info for k in ("cp210", "ch340", "usb", "uart", "esp")):
                return p.device
        if ports:
            return ports[0].device
    except Exception:
        pass
    return fallback


DEFAULT_PORT = _detect_default_port()

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    H(
        f"""
        <div class="brand">
          {mascot('low', 42)}
          <div><div class="brand-name">Si Uyuh</div><div class="brand-sub">Pantau stres harianmu</div></div>
        </div>
        """
    )

    menu = st.radio("Navigasi", list(NAV), label_visibility="collapsed")

    live = st.toggle("Pakai ESP32 (live)", value=False, key="live",
                     help="Matikan untuk mode simulasi dari file CSV.")
    port = (st.text_input("Port Serial", value=DEFAULT_PORT, key="port",
                          help="Lihat di Arduino IDE > Tools > Port. Contoh: COM3 (Windows) atau /dev/ttyUSB0 (Linux/Mac)")
            if live else DEFAULT_PORT)
    auto = st.toggle("Perbarui otomatis", value=True, key="auto")
    kepekaan = st.slider("Kepekaan deteksi stres", 1.0, 4.0, 1.0, 0.5, key="kepekaan",
                         help="1 = keputusan asli model. Makin besar, kelas Stres ringan dan Stres berat "
                              "makin mudah tercapai (peluang stres dari model diperbesar sebelum dipilih).")

    H(
        f"""
        <div class="side-card" style="margin-top:28px"><b><i></i>{'Mode live' if live else 'Mode simulasi'}</b>
        <span>{'Data dibaca dari ESP32 lewat Serial lalu diprediksi oleh model.' if live else 'Data diputar ulang dari file CSV dan belum terhubung ke ESP32.'}</span></div>
        """
    )

# =========================
# SUMBER DATA + MODEL ML (logika ada di core.py)
# =========================
BASE = Path(__file__).parent
WINDOW = 60          # pembacaan yang ditampilkan (~15 detik pada 4 Hz)
SMOOTH_K = 16        # prediksi dihaluskan dari 16 pembacaan terakhir (~4 detik). Kecilkan kalau terlalu lambat
REFRESH_S = 1.0      # jeda auto-refresh dashboard
ROW_DT = 0.25        # selang antar pembacaan (sama dengan firmware: 250 ms)
SENS_COLS = ["Heart Rate", "GSR", "Temperature"]
FOOT_HTML = '<div class="foot">Si Uyuh © 2026 | IoT-Based Stress Detection System</div>'


@st.cache_resource
def get_model():
    return core.load_model(BASE / "model.pkl")


@st.cache_data
def get_sim_csv():
    # Mode simulasi memutar ulang data ASLI hasil rekaman kalau sudah ada (minimal 60 baris valid),
    # supaya demo tidak memakai data dummy. Kalau belum ada, pakai file dummy bawaan.
    asli = BASE / "data_asli" / "dataset_asli.csv"
    if asli.exists() and asli.stat().st_size > 0:
        try:
            df = core.load_sim_csv(asli)
            df = df[df["signal_ok"] == 1].reset_index(drop=True)
            if len(df) >= 60:
                return df
        except Exception:
            pass
    return core.load_sim_csv(BASE / "dataset_dummy_sensor_v3.csv")


@st.cache_data
def get_sim_baselines():
    """Kalibrasi untuk mode simulasi: 60 detik pertama data normal tiap subjek di CSV."""
    sim = get_sim_csv()
    out = {}
    if {"status", "subject"} <= set(sim.columns):
        for s, g in sim[sim["status"] == "normal"].groupby("subject"):
            out[str(s)] = core.hitung_baseline(g.head(core.KALIB_ROWS))
    if not out:
        out["_semua"] = core.hitung_baseline(sim.head(core.KALIB_ROWS))
    return out


@st.cache_resource
def get_serial(port_name):
    return core.SerialSource(port_name, 115200, get_model(), smooth_k=SMOOTH_K)


bundle = get_model()
if bundle is None:
    st.error("File model.pkl tidak ditemukan di folder aplikasi. Jalankan train_model.py, lalu taruh model.pkl di folder ini.")
    st.stop()
model_name = bundle["nama"]
# Model mode relatif butuh riwayat lebih panjang: jendela fitur + rentang penghalusan prediksi
if core.butuh_kalibrasi(bundle):
    SMOOTH_K = int(bundle.get("halus_rows", SMOOTH_K))
    N_DATA = max(WINDOW, int(bundle.get("win", core.WIN_ROWS)) + SMOOTH_K)
else:
    N_DATA = WINDOW
_kelas_model = [str(c) for c in bundle["model"].classes_]
if not set(_kelas_model) <= set(STATE_NAME):
    st.error(f"model.pkl masih memakai kelas lama {_kelas_model}. Jalankan ulang train_model.py "
             f"dengan dataset berlabel {list(STATE_NAME)}, lalu jalankan ulang dashboard.")
    st.stop()


def _secret(name, default=""):
    """API key dibaca dari .streamlit/secrets.toml atau environment variable, TIDAK dari kode."""
    try:
        val = st.secrets.get(name)
    except Exception:
        val = None
    return val or os.environ.get(name, default)


GEMINI_KEY = _secret("GEMINI_API_KEY")
GEMINI_MODEL = _secret("GEMINI_MODEL", assistant.DEFAULT_MODEL)
GEMINI_THINKING = _secret("GEMINI_THINKING", assistant.THINKING_DEFAULT)

src = None
if live:
    src = get_serial(port)
    src.kepekaan = kepekaan          # LED/buzzer di ESP32 ikut memakai kepekaan yang sama
    raw = src.snapshot(N_DATA)
    src_label = f"Live ESP32 · {port}"
    src_text = f"ESP32 via Serial ({port})"
    hw_text = "Terhubung" if src.connected else "Tidak terhubung"
    conn_chip = chip("Terhubung", "good") if src.connected else chip("Tidak terhubung", "high")
    tx_chip = chip("Serial 115200", "good") if src.connected else chip("Menunggu", "mid")
else:
    sim = get_sim_csv()
    now_t = time.time()
    last_t = st.session_state.get("sim_t", now_t)
    pos = st.session_state.get("sim_pos", WINDOW - 1)
    if auto:  # putar CSV sesuai waktu nyata (4 baris per detik)
        pos += int(np.clip((now_t - last_t) / ROW_DT, 1, 20))
    st.session_state["sim_pos"] = pos % len(sim)
    st.session_state["sim_t"] = now_t
    raw = core.add_times(core.sim_window(sim, pos, N_DATA), step=ROW_DT)
    src_label = "Data simulasi (CSV)"
    src_text = "Simulasi dari CSV"
    hw_text = "Tidak dipakai (mode simulasi)"
    conn_chip = chip("Simulasi (CSV)", "mid")
    tx_chip = chip("Simulasi", "mid")

REC_PATH = BASE / "data_asli" / "dataset_asli.csv"
if live and src is not None:   # perekam dataset hanya di mode live (data asli, bukan simulasi)
    rec_info = src.recording_info()
    with st.sidebar:
        with st.expander("Rekam dataset", expanded=rec_info is not None):
            rec_label = st.selectbox("Kondisi yang sedang dilakukan", core.KELAS,
                                     format_func=lambda c: STATE_NAME[c], key="rec_label",
                                     disabled=rec_info is not None)
            rec_subject = st.text_input("Nama / ID subjek", value="P1", key="rec_subject",
                                        disabled=rec_info is not None)
            if rec_info is None:
                st.caption("Tekan Mulai, lakukan kondisinya sekitar 60 detik, lalu Berhenti. 3 detik pertama dibuang otomatis.")
                if st.button("Mulai rekam", key="rec_start"):
                    src.start_recording(REC_PATH, rec_label, rec_subject)
                    st.rerun()
            else:
                st.markdown(f"Merekam **{STATE_NAME[rec_info['label']]}** · {rec_info['subject']} · **{rec_info['n']}** baris")
                if st.button("Berhenti", key="rec_stop"):
                    src.stop_recording()
                    st.rerun()
            if REC_PATH.exists() and REC_PATH.stat().st_size > 0:
                rec_df = pd.read_csv(REC_PATH)
                counts = rec_df[rec_df["signal_ok"] == 1].groupby("status").size()
                st.caption("Baris valid: " + " · ".join(f"{STATE_NAME.get(k, k)} {v}" for k, v in counts.items())
                           + f" (total {int(counts.sum())})")
                st.download_button("Unduh dataset_asli.csv", REC_PATH.read_bytes(), "dataset_asli.csv",
                                   "text/csv", key="rec_dl")

KALIB_PATH = BASE / "data_asli" / "kalibrasi.json"
perlu_kalib = core.butuh_kalibrasi(bundle)
baseline = None
if perlu_kalib and live and src is not None:
    kal = src.kalibrasi_info()
    with st.sidebar:
        with st.expander("Kalibrasi (wajib sebelum prediksi)", expanded=src.baseline is None or kal is not None):
            if kal is None:
                k_subj = st.text_input("Nama / ID orang yang memakai alat",
                                       value=st.session_state.get("rec_subject", "P1"), key="kal_subject")
                st.caption("Duduk santai, tempel jari di MAX30102, pasang strap GSR. Diamkan 1-2 menit dulu, "
                           "lalu tekan Mulai. Kalibrasi mengambil 60 detik data valid.")
                if st.button("Mulai kalibrasi 60 detik", key="kal_start"):
                    src.start_kalibrasi(k_subj, KALIB_PATH)
                    st.rerun()
                tersimpan = core.muat_baseline(KALIB_PATH)
                if tersimpan:
                    pilih = st.selectbox("Atau pakai kalibrasi tersimpan", ["-"] + list(tersimpan), key="kal_pilih")
                    if pilih != "-" and st.button("Pakai kalibrasi ini", key="kal_pakai"):
                        src.baseline = tersimpan[pilih]
                        st.rerun()
            else:
                st.markdown(f"Kalibrasi **{kal['subject']}** · {kal['n']}/{kal['target']} baris valid")
                st.progress(min(kal["n"] / kal["target"], 1.0))
                if st.button("Batal", key="kal_batal"):
                    src.batal_kalibrasi()
                    st.rerun()
            if src.baseline:
                b = src.baseline
                st.caption(f"Aktif: {b.get('subject', '-')} · BPM dasar {b['bpm']:.0f} · "
                           f"GSR dasar {b['gsr']:.1f}% · {b.get('waktu', '')}")
    baseline = src.baseline
elif perlu_kalib:
    _bl = get_sim_baselines()
    _subj = str(raw["subject"].iloc[-1]) if ("subject" in raw.columns and len(raw)) else None
    baseline = _bl.get(_subj) or next(iter(_bl.values()))

ml_chip = chip(f"Aktif · {model_name}", "good")
model_text = f"{model_name} (model.pkl)"

latest_ok = bool(len(raw)) and int(raw["signal_ok"].iloc[-1]) == 1
good = raw[raw["signal_ok"] == 1].reset_index(drop=True) if len(raw) else raw
belum_kalib = perlu_kalib and not baseline
no_data = len(good) == 0 or belum_kalib

if not no_data:
    P, classes = core.predict_proba(bundle, good, baseline)
    good = good.assign(Prediksi=[classes[i] for i in core.sesuaikan_kepekaan(P, classes, kepekaan).argmax(axis=1)])
    summ = core.summarize(P, classes, SMOOTH_K, kepekaan)
    state, level, probs = summ["state"], summ["level"], summ["probs"]
    conf_pct = int(round(summ["conf"] * 100))
    stress_score = summ["score"]
    LV = {**LEVELS[level], **STATE_TEXT.get(state, {})}

    df = good.rename(columns={"bpm": "Heart Rate", "gsr": "GSR", "suhu": "Temperature"})
    bpm = int(round(float(df["Heart Rate"].iloc[-1])))
    gsr = round(float(df["GSR"].iloc[-1]), 1)
    temperature = round(float(df["Temperature"].iloc[-1]), 1)

    # faktor yang paling menonjol (hanya untuk penjelasan teks, bukan penentu kelas)
    contrib = {
        "detak jantung": 0.5 * float(np.clip((bpm - 60) / 60, 0, 1)),
        "respons kulit (GSR)": 0.35 * float(np.clip((gsr - 30) / 50, 0, 1)),
        "suhu kulit": 0.15 * float(np.clip(abs(temperature - 33.0) / 3.0, 0, 1)),
    }
    main_factor = max(contrib, key=contrib.get)
    window_sec = len(df) * ROW_DT


# =========================
# HEADER
# =========================
hour = datetime.now().hour
greeting = "Selamat pagi" if 4 <= hour < 11 else "Selamat siang" if hour < 15 else "Selamat sore" if hour < 18 else "Selamat malam"

titles = {
    "Beranda": (f"{greeting}!", "Begini kondisi tubuhmu saat ini."),
    "Sensor": ("Data sensor", "Semua pembacaan terbaru, dari yang paling baru."),
    "Analisis": ("Analisis", "Pelajari pola dari pembacaan sensormu."),
    "Perangkat": ("Perangkat", "Pastikan semua komponen siap dipakai."),
    "Asisten": ("Asisten", "Tanya apa saja soal kondisi dan data sensormu."),
}
title, subtitle = titles[menu]

h1, h2 = st.columns([3.2, 1.6])
with h1:
    H(f'<div><p class="hdr-title">{title}</p><p class="hdr-sub">{subtitle}</p></div>')
with h2:
    H(
        f'<div style="text-align:right;padding-top:6px"><span class="hdr-pill"><i></i>'
        f'{src_label} · diperbarui {datetime.now().strftime("%H:%M:%S")}</span></div>'
    )

st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

if no_data:
    if belum_kalib and len(good):
        kal_now = src.kalibrasi_info() if src is not None else None
        if kal_now:
            st.info(f"Kalibrasi berjalan: {kal_now['n']}/{kal_now['target']} baris valid. Tetap duduk santai dan jangan gerakkan jari.")
        else:
            st.info("Data sensor sudah masuk. Lakukan kalibrasi 60 detik kondisi santai dulu "
                    "(sidebar > Kalibrasi), supaya model membandingkan dengan kondisi normalmu sendiri.")
    elif live:
        st.info("Menunggu data valid dari ESP32. Pastikan port benar, sensor terpasang, dan Serial Monitor Arduino IDE ditutup.")
        if src is not None and src.error:
            st.error(f"Serial: {src.error}")
    else:
        st.info("Belum ada data valid.")
    H(FOOT_HTML)
    if auto:
        time.sleep(REFRESH_S)
        st.rerun()
    st.stop()

if not latest_ok:
    st.warning("Sinyal sensor tidak terbaca (jari atau elektroda lepas). Menampilkan pembacaan valid terakhir.")

# =========================
# BERANDA
# =========================
if menu == "Beranda":

    # warna latar kartu utama mengikuti tingkat stres
    st.markdown(
        f"<style>.st-key-card-hero{{background:{LV['tint']};border-color:transparent;}}</style>",
        unsafe_allow_html=True,
    )

    marker = float(np.clip(stress_score, 3, 97))
    tip_text = LV["tip"]
    with st.container(key="card-hero"):
        H(
            f"""
            <div class="hero">
              <div class="mascot">{mascot(level, 150)}</div>
              <div class="hero-main">
                <div class="eyebrow">Kondisi saat ini {chip(LV['pill'], LV['chip'])}</div>
                <div class="hero-title">{LV['title']}</div>
                <p class="hero-text">{LV['text']} Yang paling berpengaruh saat ini: {main_factor}.</p>
                <div class="meter">
                  <div class="segs">
                    <div style="width:40%;background:#BFE3C9"></div>
                    <div style="width:25%;background:#FFD9B3"></div>
                    <div style="width:35%;background:#FFC2C2"></div>
                  </div>
                  <div class="mark" style="left:{marker}%"></div>
                </div>
                <div class="meter-lab">
                  <span style="width:40%">Rendah</span><span style="width:25%">Sedang</span><span style="width:35%">Tinggi</span>
                </div>
                <div class="meter-score">Skor stres kamu <b>{stress_score}</b> dari 100 · keyakinan model <b>{conf_pct}%</b> ({STATE_NAME[state]})</div>
                <div class="tip">{ICON['leaf']}<div><b>Saran untuk sekarang.</b> {tip_text}</div></div>
                <p class="fine">Hasil prediksi model machine learning ({model_name}) dari data sensor, dihaluskan dari {SMOOTH_K} pembacaan terakhir. Ini bukan diagnosis.</p>
              </div>
            </div>
            """
        )

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="small")
    with c1:
        sensor_card("card-hr", "hr", bpm)
    with c2:
        sensor_card("card-gsr", "gsr", gsr)
    with c3:
        sensor_card("card-temp", "temp", temperature)

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    with st.container(key="card-trend"):
        H(
            f"""
            <div>
              <div class="ct"><span class="ico">{ICON['pulse']}</span>Perubahan dari waktu ke waktu</div>
              <p class="sub">{len(df)} pembacaan terakhir (sekitar {window_sec:.0f} detik). Area hijau adalah rentang normal.</p>
            </div>
            """
        )
        labels = {cfg["label"]: sk for sk, cfg in SENSORS.items()}
        pick = st.radio("Pilih sensor", list(labels), horizontal=True,
                        key="trend_pick", label_visibility="collapsed")
        sk = labels[pick]
        cfg = SENSORS[sk]
        s = df[cfg["col"]]
        n_lo, n_hi = cfg["norm"]

        y0, y1 = min(float(s.min()), n_lo), max(float(s.max()), n_hi)
        pad = (y1 - y0) * 0.12

        fig = go.Figure()
        fig.add_hrect(y0=n_lo, y1=n_hi, fillcolor="#BFE3C9", opacity=0.45, line_width=0, layer="below")
        fig.add_trace(
            go.Scatter(
                x=df["Waktu"], y=s, mode="lines",
                line=dict(color=BRAND, width=3, shape="spline", smoothing=0.8),
                hovertemplate="%{x|%H:%M:%S}<br>%{y:.2f} " + cfg["unit"] + "<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[df["Waktu"].iloc[-1]], y=[s.iloc[-1]], mode="markers",
                marker=dict(size=13, color="#ffffff", line=dict(width=4, color=BRAND)),
                hovertemplate="Sekarang<br>%{y:.2f} " + cfg["unit"] + "<extra></extra>",
            )
        )
        fig.add_annotation(
            x=df["Waktu"].iloc[-1], y=s.iloc[-1], text="Sekarang", showarrow=False,
            yshift=22, font=dict(color=BRAND, size=12, family="Nunito, sans-serif"),
        )
        base_layout(fig, 300)
        fig.update_layout(
            xaxis=dict(tickformat="%H:%M:%S", showgrid=False, linecolor="#F0E9E0"),
            yaxis=dict(range=[y0 - pad, y1 + pad], gridcolor="#F4EEE7", zeroline=False,
                       title=dict(text=cfg["unit"])),
        )
        st.plotly_chart(fig, width="stretch", config=CHART_CFG)

# =========================
# SENSOR
# =========================
elif menu == "Sensor":

    c1, c2, c3 = st.columns(3, gap="small")
    with c1:
        sensor_card("card-m-hr", "hr", float(df["Heart Rate"].mean()), "Rata-rata detak jantung")
    with c2:
        sensor_card("card-m-gsr", "gsr", float(df["GSR"].mean()), "Rata-rata respons kulit")
    with c3:
        sensor_card("card-m-temp", "temp", float(df["Temperature"].mean()), "Rata-rata suhu kulit")

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    show = pd.DataFrame(
        {
            "Waktu": df["Waktu"].dt.strftime("%H:%M:%S.%f").str[:-3],
            "Detak jantung (bpm)": df["Heart Rate"].map("{:.0f}".format),
            "GSR (%)": df["GSR"].map("{:.1f}".format),
            "Suhu (°C)": df["Temperature"].map("{:.2f}".format),
            "Prediksi": df["Prediksi"].map(STATE_NAME),
        }
    ).iloc[::-1]

    with st.container(key="card-table"):
        H(
            f"""
            <div>
              <div class="ct"><span class="ico">{ICON['table']}</span>Riwayat pembacaan</div>
              <p class="sub">Kartu di atas menampilkan rata-rata dari {len(df)} pembacaan terakhir.</p>
              {html_table(show)}
            </div>
            """
        )
        st.download_button("Unduh data (CSV)", df.to_csv(index=False), "sensor_data.csv", "text/csv")

# =========================
# ANALISIS
# =========================
elif menu == "Analisis":

    left, right = st.columns([1.5, 1], gap="small")

    with left:
        with st.container(key="card-scatter"):
            H(
                f"""
                <div>
                  <div class="ct"><span class="ico">{ICON['scatter']}</span>Detak jantung dan respons kulit</div>
                  <p class="sub">Setiap titik adalah satu pembacaan. Semakin ke kanan atas, tubuh semakin aktif.</p>
                </div>
                """
            )
            hr_lo, hr_hi = SENSORS["hr"]["norm"]
            g_lo, g_hi = SENSORS["gsr"]["norm"]

            fig = go.Figure()
            fig.add_shape(type="rect", x0=hr_lo, x1=hr_hi, y0=g_lo, y1=g_hi,
                          fillcolor="#BFE3C9", opacity=0.45, line_width=0, layer="below")
            fig.add_annotation(x=hr_lo + 1, y=g_hi, text="Zona tenang", showarrow=False,
                               xanchor="left", yanchor="bottom",
                               font=dict(color="#2F7D52", size=12, family="Nunito, sans-serif"))
            fig.add_trace(
                go.Scatter(
                    x=df["Heart Rate"], y=df["GSR"], mode="markers",
                    marker=dict(size=13, color="#CFC4F5", line=dict(width=2, color=BRAND)),
                    hovertemplate="%{x} bpm<br>%{y:.2f} %<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[bpm], y=[gsr], mode="markers+text", text=["Sekarang"], textposition="top center",
                    textfont=dict(color=INK, size=12),
                    marker=dict(size=18, color="#FF9FB0", line=dict(width=3, color="#ffffff")),
                    hovertemplate="Sekarang<br>%{x} bpm<br>%{y:.2f} %<extra></extra>",
                )
            )
            base_layout(fig, 360)
            fig.update_layout(
                xaxis=dict(title="Detak jantung (bpm)", gridcolor="#F4EEE7", zeroline=False,
                           range=[min(hr_lo, df["Heart Rate"].min()) - 5, max(hr_hi, df["Heart Rate"].max()) + 5]),
                yaxis=dict(title="GSR (%)", gridcolor="#F4EEE7", zeroline=False,
                           range=[min(g_lo, df["GSR"].min()) - 5, max(g_hi, df["GSR"].max()) + 8]),
            )
            st.plotly_chart(fig, width="stretch", config=CHART_CFG)

    with right:
        hr_peak_i = int(df["Heart Rate"].idxmax())
        gsr_peak_i = int(df["GSR"].idxmax())
        n_high = int((df["Heart Rate"] > hr_hi).sum())
        t_hr = df["Waktu"].iloc[hr_peak_i].strftime("%H:%M")
        t_gsr = df["Waktu"].iloc[gsr_peak_i].strftime("%H:%M")

        with st.container(key="card-insight"):
            H(
                f"""
                <div>
                  <div class="ct"><span class="ico">{ICON['list']}</span>Ringkasan singkat</div>
                  <p class="sub">Dirangkum dari {len(df)} pembacaan terakhir.</p>
                  <ul class="ins">
                    <li><span class="ico" style="background:#FFE1E6">{ICON['heart']}</span>
                      <div>Detak jantung rata-rata <b>{df['Heart Rate'].mean():.0f} bpm</b>, tertinggi
                      <b>{int(df['Heart Rate'].max())} bpm</b> pukul {t_hr}.</div></li>
                    <li><span class="ico" style="background:#FFE1E6">{ICON['alert']}</span>
                      <div><b>{n_high} dari {len(df)}</b> pembacaan detak jantung berada di atas {hr_hi} bpm.</div></li>
                    <li><span class="ico" style="background:#DDEBFF">{ICON['drop']}</span>
                      <div>Respons kulit tertinggi <b>{df['GSR'].max():.2f} %</b> pukul {t_gsr}.</div></li>
                    <li><span class="ico" style="background:#FFEBD2">{ICON['temp']}</span>
                      <div>Suhu kulit berkisar <b>{df['Temperature'].min():.1f}–{df['Temperature'].max():.1f} °C</b>.</div></li>
                  </ul>
                </div>
                """
            )

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    with st.container(key="card-proba"):
        H(
            f"""
            <div>
              <div class="ct"><span class="ico">{ICON['chip']}</span>Peluang tiap kondisi</div>
              <p class="sub">Keyakinan model {model_name} dari {SMOOTH_K} pembacaan terakhir. Kondisi terpilih:
              <b>{STATE_NAME[state]}</b> ({conf_pct}%).</p>
            </div>
            """
        )
        order = sorted(probs, key=probs.get, reverse=True)
        vals = [round(probs[c] * 100, 1) for c in order]
        figp = go.Figure(
            go.Bar(
                x=vals, y=[STATE_NAME[c] for c in order], orientation="h",
                marker=dict(color=[BRAND if c == state else "#CFC4F5" for c in order]),
                text=[f"{v:.0f}%" for v in vals], textposition="outside",
                hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
            )
        )
        base_layout(figp, 260)
        figp.update_layout(
            xaxis=dict(range=[0, 110], gridcolor="#F4EEE7", title="Peluang (%)"),
            yaxis=dict(autorange="reversed"),
            margin=dict(l=0, r=30, t=10, b=0),
        )
        st.plotly_chart(figp, width="stretch", config=CHART_CFG)

    stats = df[SENS_COLS].describe().round(2)
    stats.index = ["Jumlah", "Rata-rata", "Simpangan baku", "Minimum", "25%", "Median", "75%", "Maksimum"]
    stats = stats.rename(columns={"Heart Rate": "Detak jantung (bpm)", "GSR": "GSR (%)", "Temperature": "Suhu (°C)"})
    stats = stats.reset_index().rename(columns={"index": "Statistik"})

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    with st.expander("Lihat tabel statistik lengkap"):
        H(html_table(stats))

# =========================
# PERANGKAT
# =========================
elif menu == "Perangkat":

    left, right = st.columns(2, gap="small")

    with left:
        with st.container(key="card-conn"):
            H(
                f"""
                <div>
                  <div class="ct"><span class="ico">{ICON['chip']}</span>Status komponen</div>
                  <p class="sub">Ringkasan kesiapan sistem saat ini.</p>
                  <div class="row"><span class="k">Sensor</span><span>{conn_chip}</span></div>
                  <div class="row"><span class="k">Transmisi data</span><span>{tx_chip}</span></div>
                  <div class="row"><span class="k">Machine learning</span><span>{ml_chip}</span></div>
                </div>
                """
            )

    with right:
        with st.container(key="card-device"):
            H(
                f"""
                <div>
                  <div class="ct"><span class="ico">{ICON['list']}</span>Informasi perangkat</div>
                  <p class="sub">Konfigurasi yang dipakai sekarang.</p>
                  <div class="row"><span class="k">Sensor</span><span class="v">Detak jantung (PPG), GSR, suhu kulit</span></div>
                  <div class="row"><span class="k">Mikrokontroler</span><span class="v">ESP32 DevKit</span></div>
                  <div class="row"><span class="k">Sumber data</span><span class="v">{src_text}</span></div>
                  <div class="row"><span class="k">Koneksi hardware</span><span class="v">{hw_text}</span></div>
                  <div class="row"><span class="k">Model deteksi</span><span class="v">{model_text}</span></div>
                </div>
                """
            )

elif menu == "Asisten":

    stat = {
        "detak_jantung": sensor_status("hr", bpm)[0],
        "gsr": sensor_status("gsr", gsr)[0],
        "suhu": sensor_status("temp", temperature)[0],
    }
    normal = {SENSORS[k]["label"]: f"{SENSORS[k]['norm'][0]}-{SENSORS[k]['norm'][1]} {SENSORS[k]['unit']}"
              for k in SENSORS}
    ctx = assistant.build_context(
        source=f"port {port}", is_simulation=not live, model_name=model_name,
        kondisi=STATE_NAME[state], kode=state, keyakinan=conf_pct, level=LV["pill"], skor=stress_score,
        peluang={STATE_NAME[c]: round(probs[c] * 100, 1) for c in probs},
        terakhir=dict(bpm=bpm, gsr=gsr, suhu=temperature), status=stat, normal=normal,
        df=df, n_invalid=int((raw["signal_ok"] == 0).sum()), durasi=window_sec,
        nama_state=STATE_NAME, saran=LV["tip"],
    )
    chat = st.session_state.setdefault("chat", [])

    with st.container(key="card-llm"):
        H(
            f"""
            <div>
              <div class="ct"><span class="ico">{ICON['list']}</span>Asisten Si Uyuh</div>
              <p class="sub">Tanyakan kondisi dan data sensormu. Jawaban disusun LLM ({GEMINI_MODEL}) hanya dari data di
              dashboard. Hasil prediksi tetap dari model ML, dan ini bukan diagnosis.</p>
              {chip('LLM aktif', 'good') if GEMINI_KEY else chip('Mode offline: penjelasan otomatis tanpa LLM', 'mid')}
            </div>
            """
        )
        st.caption("Pembaruan otomatis dijeda di halaman ini supaya kamu bisa mengetik.")

    quick = ["Kenapa kondisiku terdeteksi seperti ini?", "Apa yang sebaiknya aku lakukan sekarang?",
             "Ringkas pembacaan terbaru"]
    picked = None
    for i, (col, qtxt) in enumerate(zip(st.columns(len(quick), gap="small"), quick)):
        with col:
            if st.button(qtxt, key=f"quick_{i}"):
                picked = qtxt
    typed = st.chat_input("Tulis pertanyaanmu tentang kondisi dan data sensor...")
    question = typed or picked
    if question:
        history = [(m["role"], m["text"]) for m in chat][-6:]
        with st.spinner("Menyusun jawaban..."):
            res = assistant.answer(question, ctx, history, GEMINI_KEY, GEMINI_MODEL, GEMINI_THINKING)
        chat.append(dict(role="user", text=question))
        chat.append(dict(role="model", text=res["text"], source=res["source"], error=res["error"]))

    if not chat:
        with st.container(key="card-llm-auto"):
            st.markdown("**Penjelasan otomatis saat ini**")
            st.markdown(assistant.local_explanation(ctx))
    for m in chat:
        with st.chat_message("user" if m["role"] == "user" else "assistant"):
            st.markdown(m["text"])
            if m["role"] == "model":
                st.caption("Dijawab oleh Gemini. Saran umum, bukan diagnosis." if m["source"] == "gemini"
                           else f"Penjelasan otomatis tanpa LLM ({m['error']}). Ini bukan diagnosis.")
    if chat and st.button("Hapus percakapan", key="chat_clear"):
        st.session_state["chat"] = []
        st.rerun()

    with st.expander("Data yang dikirim ke LLM (transparansi)"):
        st.caption("Hanya data di bawah ini dan pertanyaanmu yang dikirim. API key tidak pernah ditampilkan.")
        st.json(ctx)

# =========================
# FOOTER
# =========================
H(FOOT_HTML)

if auto and menu != "Asisten":  # perbarui tiap REFRESH_S detik; dijeda di halaman Asisten agar bisa mengetik
    time.sleep(REFRESH_S)
    st.rerun()
