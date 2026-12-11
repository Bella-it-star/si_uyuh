// TES LED + BUZZER (tanpa sensor, tanpa dashboard)
// Hijau D25, Kuning D27, Merah D32, Buzzer D14. Buka Serial Monitor (115200).
// Urutan diulang: hijau -> kuning -> merah -> buzzer pendek -> semua mati.
// Kalau ada yang tidak menyala: cek kaki LED (panjang = +), resistor, dan kabel ke pin tersebut.
// Kalau LED/buzzer menyala saat seharusnya MATI (terbalik), ubah AKTIF_HIGH menjadi false.
const int LED_HIJAU = 25, LED_KUNING = 27, LED_MERAH = 32, PIN_BUZZER = 14;
const bool AKTIF_HIGH = true;

void set(int pin, bool on) { digitalWrite(pin, (on == AKTIF_HIGH) ? HIGH : LOW); }

void setup() {
  Serial.begin(115200);
  int pins[4] = {LED_HIJAU, LED_KUNING, LED_MERAH, PIN_BUZZER};
  for (int i = 0; i < 4; i++) { pinMode(pins[i], OUTPUT); set(pins[i], false); }
  Serial.println("=== TES LED + BUZZER ===");
}

void loop() {
  Serial.println("Hijau D25");  set(LED_HIJAU, true);  delay(1000); set(LED_HIJAU, false);
  Serial.println("Kuning D27"); set(LED_KUNING, true); delay(1000); set(LED_KUNING, false);
  Serial.println("Merah D32");  set(LED_MERAH, true);  delay(1000); set(LED_MERAH, false);
  Serial.println("Buzzer D14"); set(PIN_BUZZER, true); delay(300);  set(PIN_BUZZER, false);
  delay(1000);
}
