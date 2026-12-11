// =====================================================================
// ESP32 - Si Uyuh (Monitoring Stres) - firmware untuk dashboard Streamlit
// Sensor  : MAX30102 (BPM), Grove GSR, DS18B20, OLED SH1106 / SSD1306 (I2C)
// Aktuator: 3 LED (Hijau D25, Kuning D27, Merah D32) + buzzer aktif D14
//
// KIRIM ke dashboard (tiap 250 ms, 4 baris/detik), format yang dibaca core.py:
//   bpm,gsr_adc,gsr,suhu,signal_ok
//   - bpm       : detak jantung (0 = belum ada)
//   - gsr_adc   : nilai mentah ADC GSR (0-4095), makin KECIL = kulit makin berkeringat
//   - gsr       : 0-100 %, makin BESAR = makin berkeringat (dihitung dari GSR_KALIB)
//   - suhu      : derajat C
//   - signal_ok : 1 = data layak dipakai (jari menempel, BPM ada, suhu terbaca), 0 = tidak
//
// TERIMA dari dashboard (hasil prediksi model ML):
//   PRED,<indeks>,<confidence>
//   indeks sama dengan KELAS di core.py:
//   0 normal       -> LED hijau, buzzer diam
//   1 stres ringan -> LED kuning, buzzer 1x bunyi pendek tiap 4 detik
//   2 stres berat  -> LED merah, buzzer 2x bunyi pendek tiap 1,5 detik
//   -1 (sinyal sensor tidak valid) atau 5 detik tanpa PRED -> semua LED dan buzzer mati.
//   Lampu baru pindah kalau kelas yang sama datang STABIL_N kali berturut-turut dengan
//   confidence >= KONF_MIN. PRED yang ragu tidak mengubah lampu.
//
// OLED mengikuti lampu: gambar lampu lalu lintas di kanan (M merah, K kuning, H hijau,
//   yang menyala terisi penuh), status besar NORMAL / RINGAN / BERAT, lalu nama warna
//   lampu dan confidence. OLED berganti bersamaan dengan LED.
//
// UJI TANPA DASHBOARD: buka Serial Monitor (115200), kirim  PRED,0,0.9  /  PRED,1,0.9  /  PRED,2,0.9
//   masing-masing 3x (STABIL_N), lalu lihat LED, buzzer dan OLED. Setiap PRED dibalas baris
//   "# PRED diterima ..." di monitor beserta hitungan tunggu-nya.
//   (Matikan dashboard dulu, port Serial hanya bisa dipakai satu program.)
//
// Library (Arduino IDE > Library Manager):
//   SparkFun MAX3010x Pulse and Proximity Sensor Library, OneWire,
//   DallasTemperature, Adafruit SSD1306, Adafruit GFX
// =====================================================================
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include "MAX30105.h"          // SparkFun, dipakai juga untuk MAX30102
#include "spo2_algorithm.h"    // algoritma resmi Maxim (BPM)

// ---------------- Pin ----------------
const int PIN_GSR    = 35;
const int PIN_DS18   = 4;
const int PIN_SDA    = 21;
const int PIN_SCL    = 22;
const int LED_HIJAU  = 25;
const int LED_KUNING = 27;
const int LED_MERAH  = 32;
const int PIN_BUZZER = 14;
const int JUMLAH_LED = 3;
const int LED_PIN[JUMLAH_LED] = {LED_HIJAU, LED_KUNING, LED_MERAH};

// Polaritas: true = HIGH menyalakan. Ubah ke false kalau LED/buzzer-mu aktif-LOW
// (mis. modul buzzer dengan transistor/relay yang menyala saat pin LOW).
const bool LED_AKTIF_HIGH    = true;
const bool BUZZER_AKTIF_HIGH = true;

// Pola buzzer (ms): bunyi sebanyak BEEP_N, tiap bunyi BEEP_ON, jeda antar bunyi BEEP_GAP, lalu diam sampai PERIODE
const uint32_t BEEP_ON_MS[3]  = {0, 120, 120};
const uint32_t BEEP_GAP_MS[3] = {0, 0,   150};
const uint8_t  BEEP_N[3]      = {0, 1,   2};
const uint32_t BEEP_PERIODE_MS[3] = {0, 4000, 1500};

// ---------------- Pengaturan ----------------
const uint8_t  ALAMAT_OLED       = 0x3C;
const uint8_t  OFFSET_KOLOM_OLED = 2;      // 2 untuk OLED SH1106 (GND-VDD-SCK-SDA), 0 untuk SSD1306 murni
const uint8_t  ROTASI_OLED       = 2;      // 2 = putar 180 derajat (pin OLED di bawah), 0 = pin OLED di atas
const uint32_t INTERVAL_KIRIM_MS = 250;    // 4 baris/detik (sama dengan ROW_DT di app.py)

// GSR_KALIB = nilai ADC GSR saat strap DILEPAS dari jari (~2500 pada rangkaian ini).
// Strap dilepas -> gsr 0 %. Makin berkeringat -> ADC turun -> gsr naik ke arah 100 %.
const int GSR_KALIB = 2500;

// Model masih sering meleset antar orang, jadi lampu hanya pindah kalau prediksi yakin
// dan konsisten. Naikkan dua nilai ini kalau lampu masih sering salah, turunkan kalau
// lampu terasa terlalu lambat berganti.
const float   KONF_MIN = 0.60;
const uint8_t STABIL_N = 3;

// ---------------- Objek sensor ----------------
Adafruit_SSD1306 oled(128, 64, &Wire, -1);
OneWire oneWire(PIN_DS18);
DallasTemperature ds18(&oneWire);
MAX30105 maxSensor;
bool oledOK = false;
bool maxOK  = false;
uint32_t tCekMaxBerikut = 0;

// ---------------- GSR ----------------
uint32_t gsrJumlah = 0;
uint32_t gsrN = 0;
uint32_t tGsrBerikut = 0;
int   gsrAdc = 0;
float gsrPersen = 0;
// Penghalus GSR (EMA). Makin KECIL angkanya = makin halus/lambat, makin besar = makin cepat/sensitif.
// 0.10 pada 4 baris/detik ~ rata-rata 2-3 detik terakhir.
const float GSR_HALUS = 0.10;
float gsrAdcHalus = -1;               // -1 = belum ada nilai awal

// ---------------- Suhu (non-blocking) ----------------
float    suhuTerakhir = NAN;
uint32_t tMintaSuhu = 0;
bool     suhuMenunggu = false;

// ---------------- MAX30102 (algoritma Maxim, non-blocking) ----------------
const int32_t PANJANG_BUFFER = 100;   // 100 sampel = 4 detik pada 25 sampel/detik
const int     GESER = 25;             // hitung ulang tiap 25 sampel baru (~1 detik)
uint32_t irBuffer[PANJANG_BUFFER];
uint32_t redBuffer[PANJANG_BUFFER];
int      isiBuffer = 0;
const uint32_t IR_MIN_JARI = 50000;

// Penghalus BPM: nilai tengah (median) dari N_RATA BPM valid terakhir (~1 nilai per detik).
// Makin besar N_RATA = makin stabil tapi makin lambat mengikuti perubahan.
const int N_RATA = 8;
const int BPM_MIN = 50, BPM_MAX = 150;   // di luar ini dianggap salah baca
const int BPM_LOMPAT_MAKS = 15;          // lonjakan > 15 BPM dari nilai sekarang diabaikan...
const int BPM_TOLAK_MAKS = 3;            // ...kecuali muncul 3x berturut-turut (berarti perubahan nyata)
int  bpmTolak = 0;
int  bpmBuf[N_RATA];
int  bpmJumlah = 0;
int  bpmIdx = 0;
int  bpmTampil = 0;
bool jariMenempel = false;

// ---------------- Aktuator ----------------
void ledSet(int pin, bool on) { digitalWrite(pin, (on == LED_AKTIF_HIGH) ? HIGH : LOW); }
void bzSet(bool on)           { digitalWrite(PIN_BUZZER, (on == BUZZER_AKTIF_HIGH) ? HIGH : LOW); }
void semuaLedOff()            { for (int i = 0; i < JUMLAH_LED; i++) ledSet(LED_PIN[i], false); }

// ---------------- Prediksi dari dashboard ----------------
const char* NAMA_KELAS[3]  = {"NORMAL", "RINGAN", "BERAT"};
const char* LABEL_KELAS[3] = {"Kondisi", "Stres", "Stres"};
const char* NAMA_LAMPU[3]  = {"HIJAU", "KUNING", "MERAH"};
const char  HURUF_LAMPU[3] = {'H', 'K', 'M'};
const int   LAMPU_Y[3]     = {53, 32, 11};   // urutan lampu lalu lintas: merah atas, hijau bawah
int      kelasAktif = -1;
float    confAktif = 0;
int      kandidat = -1;
uint8_t  kandidatN = 0;
uint32_t tPredTerakhir = 0;
uint32_t tPolaMulai = 0;   // awal siklus pola buzzer

uint32_t tKirimBerikut = 0;
uint32_t tOledBerikut = 0;

// =====================================================================
// Pengirim layar berbasis Page Addressing Mode (0xB0..0xB7):
// Mengatasi masalah layar OLED SH1106 yang hanya menyala 1 garis di pinggir
// saat memakai oled.display() bawaan SSD1306, sekaligus tetap jalan di SSD1306.
void bersihkanRamOled() {
  for (uint8_t page = 0; page < 8; page++) {
    Wire.beginTransmission(ALAMAT_OLED);
    Wire.write(0x00);
    Wire.write(0xB0 | page);
    Wire.write(0x00);
    Wire.write(0x10);
    Wire.endTransmission();

    for (uint8_t col = 0; col < 132; col += 22) {
      Wire.beginTransmission(ALAMAT_OLED);
      Wire.write(0x40);
      for (uint8_t i = 0; i < 22; i++) Wire.write((uint8_t)0x00);
      Wire.endTransmission();
    }
  }
}

void tampilOled() {
  uint8_t *buf = oled.getBuffer();
  for (uint8_t page = 0; page < 8; page++) {
    Wire.beginTransmission(ALAMAT_OLED);
    Wire.write(0x00);
    Wire.write(0xB0 | page);
    Wire.write(0x00 | (OFFSET_KOLOM_OLED & 0x0F));
    Wire.write(0x10 | (OFFSET_KOLOM_OLED >> 4));
    Wire.endTransmission();

    uint16_t base = (uint16_t)page * 128;
    for (uint8_t chunk = 0; chunk < 128; chunk += 32) {
      Wire.beginTransmission(ALAMAT_OLED);
      Wire.write(0x40);
      Wire.write(&buf[base + chunk], 32);
      Wire.endTransmission();
    }
  }
}

// =====================================================================
void setKelas(int k) {
  if (k == kelasAktif) return;
  kelasAktif = k;
  semuaLedOff();
  bzSet(false);
  tPolaMulai = millis();                    // pola buzzer mulai dari awal untuk kelas baru
  tOledBerikut = millis();                  // tanpa ini OLED bisa telat 1 detik dari LED
  if (k == 0)      ledSet(LED_HIJAU, true);    // normal
  else if (k == 1) ledSet(LED_KUNING, true);   // stres ringan
  else if (k == 2) ledSet(LED_MERAH, true);    // stres berat
}

void terimaPred(int k, float conf) {
  tPredTerakhir = millis();                 // PRED yang ragu tetap tanda dashboard masih hidup
  if (k == -1) {
    kandidatN = 0;
    setKelas(-1);
    return;
  }
  if (conf < KONF_MIN) {
    kandidatN = 0;
    return;
  }
  if (k == kelasAktif) {
    confAktif = conf;
    kandidatN = 0;
    return;
  }
  if (k != kandidat) {
    kandidat = k;
    kandidatN = 0;
  }
  kandidatN++;
  if (kandidatN < STABIL_N) return;
  kandidatN = 0;
  confAktif = conf;
  setKelas(k);
}

// Buzzer tanpa delay(): posisi di dalam siklus menentukan hidup/mati
void updateBuzzer() {
  uint32_t now = millis();
  // Dashboard tidak mengirim prediksi lagi -> matikan semua
  if (kelasAktif != -1 && now - tPredTerakhir > 5000) setKelas(-1);

  if (kelasAktif < 1 || kelasAktif > 2) { bzSet(false); return; }
  uint32_t t = (now - tPolaMulai) % BEEP_PERIODE_MS[kelasAktif];
  bool on = false;
  for (uint8_t i = 0; i < BEEP_N[kelasAktif]; i++) {
    uint32_t awal = i * (BEEP_ON_MS[kelasAktif] + BEEP_GAP_MS[kelasAktif]);
    if (t >= awal && t < awal + BEEP_ON_MS[kelasAktif]) on = true;
  }
  bzSet(on);
}

void bacaGSR() {
  if ((int32_t)(millis() - tGsrBerikut) < 0) return;
  tGsrBerikut = millis() + 10;        // 100 sampel per detik
  gsrJumlah += analogRead(PIN_GSR);
  gsrN++;
}

void bacaSuhuNonBlocking() {
  if (!suhuMenunggu) {
    ds18.requestTemperatures();
    tMintaSuhu = millis();
    suhuMenunggu = true;
  } else if (millis() - tMintaSuhu >= 800) {
    float t = ds18.getTempCByIndex(0);
    if (t > -100) suhuTerakhir = t;   // -127 = sensor tidak terbaca
    suhuMenunggu = false;
  }
}

void hitungBpm() {
  jariMenempel = irBuffer[PANJANG_BUFFER - 1] >= IR_MIN_JARI;
  if (!jariMenempel) {
    bpmJumlah = 0;
    bpmIdx = 0;
    bpmTampil = 0;
    bpmTolak = 0;
    return;
  }
  int32_t spo2, heartRate;
  int8_t spo2Valid, heartRateValid;
  maxim_heart_rate_and_oxygen_saturation(irBuffer, PANJANG_BUFFER, redBuffer,
                                         &spo2, &spo2Valid, &heartRate, &heartRateValid);
  if (!heartRateValid || heartRate < BPM_MIN || heartRate > BPM_MAX) return;

  // Tolak lonjakan tiba-tiba (jari bergeser, cahaya masuk), terima kalau berulang
  if (bpmTampil > 0 && abs((int)heartRate - bpmTampil) > BPM_LOMPAT_MAKS) {
    bpmTolak++;
    if (bpmTolak < BPM_TOLAK_MAKS) return;
    bpmJumlah = 0;                       // perubahan nyata: mulai ulang dari nilai baru
    bpmIdx = 0;
  }
  bpmTolak = 0;

  bpmBuf[bpmIdx] = heartRate;
  bpmIdx = (bpmIdx + 1) % N_RATA;
  if (bpmJumlah < N_RATA) bpmJumlah++;

  // Median: urutkan salinan buffer, ambil nilai tengah (tahan terhadap satu-dua nilai aneh)
  int urut[N_RATA];
  for (int i = 0; i < bpmJumlah; i++) urut[i] = bpmBuf[i];
  for (int i = 1; i < bpmJumlah; i++) {
    int v = urut[i], j = i - 1;
    while (j >= 0 && urut[j] > v) { urut[j + 1] = urut[j]; j--; }
    urut[j + 1] = v;
  }
  bpmTampil = (bpmJumlah % 2) ? urut[bpmJumlah / 2]
                              : (urut[bpmJumlah / 2 - 1] + urut[bpmJumlah / 2]) / 2;
}

void siapkanMAX30102() {
  Wire.beginTransmission(0x57);
  if (Wire.endTransmission() == 0 && maxSensor.begin(Wire, I2C_SPEED_STANDARD)) {
    // kecerahan 60, rata-rata 4, mode Merah+IR, 100 sps (efektif 25/detik), pulsa 411, ADC 4096
    maxSensor.setup(60, 4, 2, 100, 411, 4096);
    Wire.setClock(100000);
    isiBuffer = 0;
    maxOK = true;
  }
}

void bacaMAX30102() {
  if (!maxOK) {
    // Cek ulang otomatis tiap 2 detik kalau kabel MAX30102 baru dirapikan tanpa perlu tekan Reset
    if ((int32_t)(millis() - tCekMaxBerikut) >= 0) {
      tCekMaxBerikut = millis() + 2000;
      siapkanMAX30102();
      if (maxOK) Serial.println("# MAX30102 OK (tersambung)");
    }
    return;
  }
  maxSensor.check();                  // ambil data baru dari FIFO, tidak menunggu
  while (maxSensor.available()) {
    redBuffer[isiBuffer] = maxSensor.getFIFORed();
    irBuffer[isiBuffer]  = maxSensor.getFIFOIR();
    maxSensor.nextSample();
    isiBuffer++;
    if (isiBuffer >= PANJANG_BUFFER) {
      hitungBpm();
      for (int i = GESER; i < PANJANG_BUFFER; i++) {   // buang 25 sampel terlama
        redBuffer[i - GESER] = redBuffer[i];
        irBuffer[i - GESER]  = irBuffer[i];
      }
      isiBuffer = PANJANG_BUFFER - GESER;
    }
  }
}

void kirimData() {
  if (gsrN > 0) {
    float baru = (float)gsrJumlah / gsrN;
    if (gsrAdcHalus < 0) gsrAdcHalus = baru;                 // nilai awal
    else gsrAdcHalus += GSR_HALUS * (baru - gsrAdcHalus);    // EMA: bergerak pelan ke nilai baru
  }
  gsrJumlah = 0;
  gsrN = 0;
  gsrAdc = (int)(gsrAdcHalus + 0.5);
  gsrPersen = constrain((GSR_KALIB - gsrAdcHalus) * 100.0 / GSR_KALIB, 0.0, 100.0);

  bool suhuOK = !isnan(suhuTerakhir);
  int signalOk = (jariMenempel && bpmTampil > 0 && suhuOK) ? 1 : 0;

  // bpm,gsr_adc,gsr,suhu,signal_ok
  Serial.print(bpmTampil);               Serial.print(',');
  Serial.print(gsrAdc);                  Serial.print(',');
  Serial.print(gsrPersen, 1);            Serial.print(',');
  Serial.print(suhuOK ? suhuTerakhir : 0.0, 2); Serial.print(',');
  Serial.println(signalOk);
}

// OLED monokrom tidak bisa berwarna, jadi warna lampu ditunjukkan lewat posisi dan huruf
void gambarLampu() {
  oled.drawRoundRect(106, 0, 22, 64, 5, SSD1306_WHITE);
  for (int i = 0; i < 3; i++) {
    bool nyala = (i == kelasAktif);
    if (nyala) oled.fillCircle(117, LAMPU_Y[i], 7, SSD1306_WHITE);
    else       oled.drawCircle(117, LAMPU_Y[i], 7, SSD1306_WHITE);
    oled.setTextColor(nyala ? SSD1306_BLACK : SSD1306_WHITE);
    oled.setCursor(115, LAMPU_Y[i] - 3);
    oled.print(HURUF_LAMPU[i]);
  }
  oled.setTextColor(SSD1306_WHITE);
}

void updateOled() {
  if (!oledOK || (int32_t)(millis() - tOledBerikut) < 0) return;
  tOledBerikut = millis() + 1000;
  oled.clearDisplay();
  oled.setTextSize(1);
  oled.setCursor(0, 0);
  oled.print("BPM : ");
  if (!maxOK) oled.print("cek sensor");
  else if (!jariMenempel) oled.print("tempel jari");
  else if (bpmTampil == 0) oled.print("menghitung");
  else oled.print(bpmTampil);
  oled.setCursor(0, 9);
  oled.print("GSR : "); oled.print(gsrPersen, 0); oled.print(" %");
  oled.setCursor(0, 18);
  oled.print("Suhu: ");
  if (isnan(suhuTerakhir)) oled.print("--");
  else { oled.print(suhuTerakhir, 1); oled.print(" C"); }

  if (kelasAktif >= 0) {
    oled.setCursor(0, 29);
    oled.print(LABEL_KELAS[kelasAktif]);
    oled.setCursor(0, 39);
    oled.setTextSize(2);
    oled.print(NAMA_KELAS[kelasAktif]);
    oled.setTextSize(1);
    oled.setCursor(0, 57);
    oled.print(NAMA_LAMPU[kelasAktif]);
    oled.print(" yakin ");
    oled.print((int)(confAktif * 100 + 0.5));
    oled.print('%');
  } else {
    oled.setCursor(0, 36);
    oled.print("Lampu mati");
    oled.setCursor(0, 46);
    oled.print("tunggu prediksi");
  }
  gambarLampu();
  tampilOled();
}

void bacaPerintah() {
  static String buf;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      buf.trim();
      if (buf.startsWith("PRED,")) {
        int koma = buf.indexOf(',', 5);
        String sk = buf.substring(5, koma > 0 ? koma : buf.length());
        sk.trim();
        int k = sk.toInt();
        if (sk.length() == 0 || (k == 0 && sk[0] != '0')) k = 99;   // bukan angka -> tolak
        float conf = koma > 0 ? buf.substring(koma + 1).toFloat() : 0;
        if (k >= -1 && k <= 2) {
          terimaPred(k, conf);
          Serial.print("# PRED diterima: kelas=");
          Serial.print(k);
          Serial.print(" conf=");
          Serial.print(conf, 2);
          if (k == -1) Serial.println(" -> lampu mati");
          else if (k == kelasAktif) Serial.println(" -> lampu aktif");
          else if (conf < KONF_MIN) Serial.println(" -> ragu, lampu tetap");
          else {
            Serial.print(" -> tunggu ");
            Serial.print(kandidatN);
            Serial.print('/');
            Serial.println(STABIL_N);
          }
        } else {
          Serial.println("# PRED ditolak (kelas di luar 0-2)");
        }
      }
      buf = "";
    } else if (buf.length() < 32) {
      buf += c;
    }
  }
}

// =====================================================================
void setup() {
  Serial.begin(115200);
  delay(300);
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_GSR, ADC_11db);

  for (int i = 0; i < JUMLAH_LED; i++) pinMode(LED_PIN[i], OUTPUT);
  pinMode(26, OUTPUT); digitalWrite(26, LOW);   // LED hijau kedua (D26) tidak dipakai
  pinMode(PIN_BUZZER, OUTPUT);
  semuaLedOff();
  bzSet(false);

  // Tes cepat aktuator saat menyala: hijau, kuning, merah, lalu buzzer
  for (int i = 0; i < JUMLAH_LED; i++) { ledSet(LED_PIN[i], true); delay(250); ledSet(LED_PIN[i], false); }
  bzSet(true); delay(150); bzSet(false);

  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(100000);   // 100 kHz lebih stabil untuk kabel jumper breadboard

  Wire.beginTransmission(ALAMAT_OLED);
  bool adaOledI2C = (Wire.endTransmission() == 0);
  oledOK = adaOledI2C && oled.begin(SSD1306_SWITCHCAPVCC, ALAMAT_OLED, true, false);
  if (oledOK) {
    // Pastikan mode Page Addressing aktif (untuk SSD1306; diabaikan dengan aman oleh SH1106)
    Wire.beginTransmission(ALAMAT_OLED);
    Wire.write(0x00);
    Wire.write(0x20);
    Wire.write(0x02);
    Wire.write(0xAF);
    Wire.endTransmission();

    bersihkanRamOled();
    oled.setRotation(ROTASI_OLED);
    oled.clearDisplay();
    oled.setTextColor(SSD1306_WHITE);
    oled.setTextSize(1);
    oled.setCursor(0, 0);
    oled.println("Si Uyuh");
    oled.println("Menyiapkan sensor...");
    tampilOled();
  }

  siapkanMAX30102();
  tCekMaxBerikut = millis() + 2000;

  ds18.begin();
  ds18.setWaitForConversion(false);

  // Baris yang diawali '#' diabaikan dashboard, tapi terlihat di Serial Monitor
  Serial.println(oledOK ? "# OLED OK" : "# OLED tidak terdeteksi");
  Serial.println(maxOK  ? "# MAX30102 OK" : "# MAX30102 tidak terdeteksi");
  Serial.println(ds18.getDeviceCount() > 0 ? "# DS18B20 OK" : "# DS18B20 tidak terdeteksi");
  Serial.println("bpm,gsr_adc,gsr,suhu,signal_ok");

  tKirimBerikut = millis() + INTERVAL_KIRIM_MS;
}

void loop() {
  bacaMAX30102();
  bacaGSR();
  bacaSuhuNonBlocking();
  bacaPerintah();
  updateBuzzer();

  if ((int32_t)(millis() - tKirimBerikut) >= 0) {
    tKirimBerikut += INTERVAL_KIRIM_MS;
    kirimData();
    updateOled();
  }
}
