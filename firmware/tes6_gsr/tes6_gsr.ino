// TES 6 - Sensor GSR (Grove)
// Butuh  : GSR VCC ke 3V3, GND ke GND, SIG ke D35. Pakai strap di 2 jari.
// Cara   : buka Serial Plotter (115200). Lepas jari -> catat nilai.
//          Pakai strap -> nilai berubah. Tarik napas dalam / tegang -> nilai bergeser lagi.
// Hasil  : nilai 0-4095 yang BERUBAH saat strap dipakai/dilepas.
//          Selalu 0 atau 4095 = kabel SIG/VCC/GND salah.

const int PIN_GSR = 35;
const int N_SAMPEL = 20;

void setup() {
  Serial.begin(115200);
  delay(500);
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_GSR, ADC_11db);
  Serial.println();
  Serial.println("=== TES 6: GSR ===");
}

void loop() {
  long total = 0;
  for (int i = 0; i < N_SAMPEL; i++) {
    total += analogRead(PIN_GSR);
    delay(5);
  }
  int gsr = total / N_SAMPEL;

  // Format "nama:nilai" supaya enak dilihat di Serial Plotter
  Serial.print("GSR:");
  Serial.println(gsr);
  delay(100);
}
