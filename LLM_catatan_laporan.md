# Catatan Asisten LLM (bahan untuk bagian "Pengembangan Lanjutan" di laporan)

## Peran LLM dalam sistem
LLM (Gemini API) hanya **menjelaskan** kondisi dan memberi saran umum. Penentu kondisi tetap model machine learning
(`model.pkl`). Asisten bersifat opsional: kalau LLM tidak tersedia, sistem inti tetap berjalan.

## Alur data
Sensor -> ESP32 -> CSV Serial -> dashboard (model.predict) -> hasil prediksi + data sensor
-> **konteks JSON** -> Gemini API -> jawaban tampil di menu "Asisten".
Kondisi prediksi juga dikirim balik ke ESP32 untuk LED, buzzer, dan OLED (tidak melalui LLM).

## Data yang dikirim ke LLM (dapat dilihat di dashboard: Asisten > "Data yang dikirim ke LLM")
Sumber data (simulasi atau live), nama model, kondisi + keyakinan + peluang tiap kelas, pembacaan sensor terakhir
dan statusnya, rentang normal, ringkasan jendela terakhir (rata-rata, minimum, maksimum, jumlah per kondisi),
serta pertanyaan pengguna. Tidak ada nama, ID subjek, maupun API key.

## Pengaman (sesuai ketentuan guideline)
- LLM dilarang mengarang nilai sensor, confidence, atau hasil prediksi; bila data tidak ada ia harus menyatakannya.
- Jika data berasal dari simulasi, jawaban wajib menyebutkannya.
- Bukan diagnosis; saran hanya umum (napas, istirahat, peregangan, minum air).
- Tanpa API key / internet putus / kuota habis / jawaban diblokir: otomatis jatuh ke **penjelasan lokal** berbasis template
  dari data yang sama (tanpa LLM), dan alasannya ditampilkan.
- API key dibaca dari `.streamlit/secrets.toml` atau environment variable `GEMINI_API_KEY`, tidak ada di kode.
  `secrets.toml` sudah masuk `.gitignore`. Jangan masukkan key ke laporan.

## Cara memasang API key
1. Buat API key di Google AI Studio (akun Google biasa, ada tier gratis dengan kuota).
2. Salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml`, isi `GEMINI_API_KEY`.
3. Jalankan ulang `streamlit run app.py`. Chip di menu Asisten berubah menjadi "LLM aktif".
4. Jika muncul "model tidak ditemukan", isi `GEMINI_MODEL` dengan nama model yang tersedia di akunmu (lihat AI Studio).

## Contoh interaksi (ISI dari uji nyata, sertakan screenshot di laporan)
- Pertanyaan: "Kenapa kondisiku terdeteksi seperti ini?"
- Jawaban asisten: ...
- Data konteks yang dikirim saat itu: (screenshot expander "Data yang dikirim ke LLM")

## Batasan
Jawaban LLM dapat keliru atau berbeda tiap kali; karena itu ia hanya diberi konteks data nyata dan tidak menentukan
prediksi. Kualitas penjelasan bergantung pada akurasi model dan sensor. Bukan alat diagnosis atau pengganti tenaga kesehatan.
