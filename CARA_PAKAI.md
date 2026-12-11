# Cara pakai Si Uyuh dengan ESP32 asli

## 1. Upload firmware ke ESP32
1. Buka `firmware/esp32_si_uyuh/esp32_si_uyuh.ino` di Arduino IDE.
2. (Sekali saja) Ukur `GSR_KALIB`: upload `tes6_gsr`, lepas strap GSR dari jari, catat angka ADC-nya,
   lalu isi angka itu di baris `const int GSR_KALIB = ...;`.
3. Pilih board **ESP32 Dev Module**, port **COM5**, lalu Upload.
4. Buka Serial Monitor (115200) sebentar. Harus muncul `# OLED OK`, `# MAX30102 OK`, `# DS18B20 OK`,
   lalu baris angka seperti `78,1820,11.1,33.25,1`.
5. **Tutup Serial Monitor** (port hanya bisa dipakai satu program).

## 2. Jalankan dashboard
```
pip install -r requirements.txt
streamlit run app.py
```
Di sidebar: nyalakan **Pakai ESP32 (live)**, isi **Port Serial** = `COM5`.

`model.pkl` dilatih dengan scikit-learn 1.10. Kalau dashboard gagal memuat model (versi scikit-learn
di laptop berbeda), latih ulang dulu: `python train_model.py data_asli/dataset_asli.csv` (sekitar 1 menit).

Di Mac (folder ini sudah punya `.venv` berisi semua library):
```
.venv/bin/streamlit run app.py
```
Port Serial di Mac berbentuk `/dev/cu.usbserial-XXXX` (lihat Arduino IDE > Tools > Port).

## 3. Rekam dataset (di dashboard)
Sidebar > **Rekam dataset**:
1. Pilih kondisi (Normal / Stres ringan / Stres berat) dan isi nama/ID subjek (P1, P2, ...).
2. Tekan **Mulai rekam**, lakukan kondisinya ~60 detik, lalu **Berhenti**.
3. Ulangi untuk semua kondisi dan semua orang.
Data tersimpan di `data_asli/dataset_asli.csv` (4 baris per detik). Baris dengan `signal_ok = 0`
(jari lepas, BPM belum terhitung) ikut tersimpan tapi otomatis dibuang saat training.

Saran cara memancing kondisi:
- Normal: duduk santai, napas pelan, membaca atau mendengar musik tenang.
- Stres ringan: tugas dengan tekanan ringan, misalnya soal hitungan mudah dengan batas waktu longgar.
- Stres berat: hitung mundur 1000 dikurangi 7 dengan cepat sambil diawasi, Stroop test cepat,
  soal sulit dengan batas waktu ketat.

## 4. Latih ulang model dengan data asli
Model sekarang memakai **kalibrasi per orang**: fiturnya adalah kenaikan BPM dan GSR dibanding
kondisi santai orang itu sendiri (dalam persen), diringkas per jendela 20 detik (suhu tidak dipakai).
Model utama "GB bertingkat": urutan normal < stres ringan < stres berat, dan kenaikan BPM/GSR
tidak pernah menurunkan tingkat stres yang diprediksi.
- Saat merekam dataset, setiap orang WAJIB punya sesi **Normal** minimal 60 detik, dan sebaiknya
  sesi Normal itu direkam PERTAMA (setelah duduk santai 1-2 menit). 60 detik pertama sesi Normal
  pertama dipakai sebagai kalibrasi orang itu.
- Acak urutan Stres ringan / Stres berat antar orang, dan istirahat 2-3 menit di antaranya.

```
python train_model.py data_asli/dataset_asli.csv
```
Menghasilkan `model.pkl` baru, `confusion_matrix.png`, dan `hasil_perbandingan_model.csv`
(bahan laporan). Rekam minimal 2 orang agar uji per subjek (LOSO) bisa jalan.
Lalu jalankan ulang `streamlit run app.py`.

## Kalibrasi sebelum prediksi live
Di sidebar ada **Kalibrasi (wajib sebelum prediksi)**:
1. Isi nama/ID orang yang memakai alat.
2. Duduk santai, tempel jari di MAX30102, pasang strap GSR, diamkan 1-2 menit.
3. Tekan **Mulai kalibrasi 60 detik** dan tetap diam sampai selesai.
Hasilnya disimpan di `data_asli/kalibrasi.json`, jadi lain kali bisa pilih "Pakai kalibrasi tersimpan".
Selama belum kalibrasi, dashboard tidak memprediksi dan LED/buzzer mati.

## 5. Atur kepekaan (kalau kelas stres terlalu susah tercapai)
Di sidebar ada slider **Kepekaan deteksi stres** (1.0 - 4.0):
- 1.0 = keputusan asli model.
- Dinaikkan (misalnya 1.5 atau 2.0) = Stres ringan dan Stres berat lebih mudah muncul.
Ini mengatur ambang keputusan dari peluang yang dihasilkan model ML (bukan aturan if-else),
dan LED/buzzer di ESP32 ikut memakai nilai yang sama. Atur SETELAH model dilatih dengan data asli.

## 6. Prediksi live
Dengan model baru, dashboard mengirim `PRED,<kelas>,<confidence>` ke ESP32:
- Normal -> LED hijau (D25), buzzer diam
- Stres ringan -> LED kuning (D27), buzzer bunyi 1x pendek tiap 4 detik
- Stres berat -> LED merah (D32), buzzer bunyi 2x pendek tiap 1,5 detik
- Sinyal tidak valid ~2 detik (jari lepas) atau dashboard ditutup -> semua LED dan buzzer mati
(LED hijau kedua di D26 tidak dipakai lagi.)

Uji LED/buzzer tanpa sensor: upload `firmware/tes_led_buzzer`.
Uji tanpa dashboard: upload `esp32_si_uyuh`, buka Serial Monitor (115200, New Line), kirim
`PRED,0,0.9`, `PRED,1,0.9`, `PRED,2,0.9` masing-masing 3x, atau `PRED,-1,0`. ESP32 membalas
`# PRED diterima ...` beserta hitungan `tunggu 1/3`, `2/3`.
Lampu baru pindah kalau kelas yang sama datang 3x berturut-turut (`STABIL_N`) dengan confidence
minimal 0.60 (`KONF_MIN`). Dashboard mengirim PRED 4x per detik, jadi jedanya kurang dari 1 detik.
Kalau LED/buzzer menyala terbalik (menyala saat seharusnya mati), ubah `LED_AKTIF_HIGH` atau
`BUZZER_AKTIF_HIGH` menjadi `false` di firmware.
OLED menampilkan BPM, GSR, suhu, kondisi hasil prediksi, dan gambar lampu lalu lintas (M merah,
K kuning, H hijau) yang terisi sesuai LED yang sedang menyala.

## Kalau GSR / BPM terlalu sensitif (angka loncat-loncat)
Pengaturan di bagian atas `firmware/esp32_si_uyuh/esp32_si_uyuh.ino`:
- `GSR_HALUS` (awal 0.10): kecilkan (mis. 0.05) supaya GSR lebih halus, besarkan (mis. 0.2) supaya lebih cepat.
- `N_RATA` (awal 8): jumlah BPM yang diambil nilai tengahnya. Besarkan supaya BPM lebih stabil.
- `BPM_LOMPAT_MAKS` (awal 15): lonjakan BPM lebih dari ini diabaikan, kecuali muncul 3x berturut-turut.
- `BPM_MIN` / `BPM_MAX` (awal 50 / 150): BPM di luar rentang ini dianggap salah baca.
- `KONF_MIN` (awal 0.60) dan `STABIL_N` (awal 3): naikkan kalau lampu masih sering salah,
  turunkan kalau lampu terlalu lambat berganti. Pada data P1-P4, 0.60 meloloskan sekitar 2/3
  prediksi dan menaikkan precision Stres berat dari 0.67 ke 0.77.
Di `app.py`: `SMOOTH_K` (awal 16 = ~4 detik) mengatur seberapa halus perubahan kelas prediksi.
Setelah mengubah penghalus, sebaiknya rekam ulang dataset lalu latih ulang model, supaya model
belajar dari data yang sudah halus.
