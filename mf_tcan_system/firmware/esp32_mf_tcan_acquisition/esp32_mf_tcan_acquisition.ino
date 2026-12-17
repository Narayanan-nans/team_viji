/*
 * Intelligent Physiotherapy Exercise Form Correction and Resistance Monitoring
 * Using a Multimodal Fusion Temporal Convolutional Attention Network (MF-TCAN)
 *
 * ESP32 DevKit Sensor Acquisition & Real-Time Feedback Firmware
 * Hardware:
 *   - MPU6050 (or WHO_AM_I=0x70 compatible IMU): I2C SDA=GPIO21, SCL=GPIO22
 *   - 5 kg Bar-Type Load Cell + HX711 Amplifier: DT=GPIO32, SCK=GPIO33 (80 SPS mode)
 *   - SSD1306 128x64 OLED Display: I2C 0x3C (shared SDA=21, SCL=22)
 *   - Piezo Buzzer: GPIO25
 *   - Manual pulley and cable mechanism (NO DC motor, NO motor driver, NO PID)
 *
 * Output CSV format (50 Hz synchronized):
 *   timestamp_ms,ax,ay,az,gx,gy,gz,pitch_deg,roll_deg,force_n,sensor_ok
 *
 * Serial feedback input from Python live inference app:
 *   FB:<CLASS>|<FORCE_STATUS>|<REP_COUNT>|<CONF_PCT>\n
 *   e.g. FB:Correct_Form|Normal_Force|5|96
 *
 * Serial calibration commands:
 *   TARE        -> Tare load cell at zero load
 *   CAL:<grams> -> Calibrate load cell with known reference mass (e.g. CAL:1000)
 *   CAL_IMU     -> Re-run stationary accelerometer/gyroscope bias calibration
 *   MODE_JSON   -> Switch serial telemetry to JSON lines
 *   MODE_CSV    -> Switch serial telemetry to CSV lines (default)
 */

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <math.h>

// ---------------- Pin & Hardware Configuration ----------------
constexpr uint8_t I2C_SDA_PIN = 21;
constexpr uint8_t I2C_SCL_PIN = 22;
constexpr uint8_t HX711_DT_PIN = 32;
constexpr uint8_t HX711_SCK_PIN = 33;
constexpr uint8_t BUZZER_PIN = 25;

constexpr uint8_t OLED_ADDR = 0x3C;
constexpr uint8_t OLED_WIDTH = 128;
constexpr uint8_t OLED_HEIGHT = 64;
Adafruit_SSD1306 display(OLED_WIDTH, OLED_HEIGHT, &Wire, -1);

// ---------------- Acquisition & Filter Parameters ----------------
constexpr uint16_t SAMPLE_RATE_HZ = 50;
constexpr uint32_t SAMPLE_PERIOD_US = 1000000UL / SAMPLE_RATE_HZ;
constexpr float GRAVITY = 9.80665f;
constexpr float COMP_ALPHA = 0.96f;

// ---------------- Sensor State ----------------
uint8_t mpuAddr = 0x68;
uint8_t mpuWhoAmI = 0x00;
bool mpuReady = false;
bool hx711Ready = false;
bool oledReady = false;
bool outputJson = false;

// IMU bias offsets (calibrated while stationary)
float axBias = 0.0f, ayBias = 0.0f, azBias = 0.0f;
float gxBias = 0.0f, gyBias = 0.0f, gzBias = 0.0f;

// Complementary filter orientation state
float pitchDeg = 0.0f;
float rollDeg = 0.0f;
uint32_t lastFilterUs = 0;

// HX711 calibration state (5 kg bar-type load cell)
long hx711Offset = 0;
float hx711ScaleCountsPerGram = 420.0f; // Update using CAL:<grams> with reference weight
float lastValidForceN = 0.0f;
uint8_t hx711MissCount = 0;

// Timing & non-blocking feedback state
uint32_t nextSampleUs = 0;
uint32_t buzzerOffMs = 0;
String serialRxBuffer = "";
String lastFormClass = "Ready";
String lastForceStatus = "Normal";
int lastRepCount = 0;
int lastConfPct = 0;

// ---------------- Low-Level I2C Helpers (supports MPU6050 0x68 & clones 0x70) ----------------
bool i2cWriteReg(uint8_t addr, uint8_t reg, uint8_t val) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

bool i2cReadBytes(uint8_t addr, uint8_t reg, uint8_t *buf, size_t len) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(addr, (uint8_t)len) != len) return false;
  for (size_t i = 0; i < len; i++) {
    buf[i] = Wire.read();
  }
  return true;
}

bool initMPU() {
  for (uint8_t addr : { (uint8_t)0x68, (uint8_t)0x69 }) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      mpuAddr = addr;
      if (!i2cReadBytes(mpuAddr, 0x75, &mpuWhoAmI, 1)) return false;
      if (!i2cWriteReg(mpuAddr, 0x6B, 0x00)) return false; // Wake up
      delay(100);
      if (!i2cWriteReg(mpuAddr, 0x1A, 0x04)) return false; // DLPF ~21 Hz
      if (!i2cWriteReg(mpuAddr, 0x1B, 0x08)) return false; // Gyro +/-500 deg/s
      if (!i2cWriteReg(mpuAddr, 0x1C, 0x10)) return false; // Accel +/-8g
      return true;
    }
  }
  return false;
}

bool readMPURaw(float &ax, float &ay, float &az, float &gx, float &gy, float &gz) {
  uint8_t raw[14];
  if (!i2cReadBytes(mpuAddr, 0x3B, raw, sizeof(raw))) return false;
  int16_t rawAx = (int16_t)((raw[0] << 8) | raw[1]);
  int16_t rawAy = (int16_t)((raw[2] << 8) | raw[3]);
  int16_t rawAz = (int16_t)((raw[4] << 8) | raw[5]);
  int16_t rawGx = (int16_t)((raw[8] << 8) | raw[9]);
  int16_t rawGy = (int16_t)((raw[10] << 8) | raw[11]);
  int16_t rawGz = (int16_t)((raw[12] << 8) | raw[13]);

  ax = (rawAx / 4096.0f) * GRAVITY;
  ay = (rawAy / 4096.0f) * GRAVITY;
  az = (rawAz / 4096.0f) * GRAVITY;
  gx = (rawGx / 65.5f); // deg/s
  gy = (rawGy / 65.5f); // deg/s
  gz = (rawGz / 65.5f); // deg/s
  return true;
}

void calibrateIMU(int samples = 150) {
  if (!mpuReady) return;
  float sax = 0, say = 0, saz = 0, sgx = 0, sgy = 0, sgz = 0;
  int valid = 0;
  for (int i = 0; i < samples; i++) {
    float ax, ay, az, gx, gy, gz;
    if (readMPURaw(ax, ay, az, gx, gy, gz)) {
      sax += ax; say += ay; saz += az;
      sgx += gx; sgy += gy; sgz += gz;
      valid++;
    }
    delay(5);
  }
  if (valid > 0) {
    axBias = sax / valid;
    ayBias = say / valid;
    azBias = (saz / valid) - GRAVITY; // Preserve 1g on Z axis
    gxBias = sgx / valid;
    gyBias = sgy / valid;
    gzBias = sgz / valid;
  }
}

// ---------------- Non-Blocking HX711 Driver (DT=32, SCK=33) ----------------
bool hx711IsReady() {
  return digitalRead(HX711_DT_PIN) == LOW;
}

bool readHX711Raw(long &value) {
  if (!hx711IsReady()) return false;
  uint32_t data = 0;
  for (int i = 0; i < 24; i++) {
    digitalWrite(HX711_SCK_PIN, HIGH);
    delayMicroseconds(1);
    data = (data << 1) | (digitalRead(HX711_DT_PIN) ? 1UL : 0UL);
    digitalWrite(HX711_SCK_PIN, LOW);
    delayMicroseconds(1);
  }
  // 25th pulse selects Channel A, Gain 128
  digitalWrite(HX711_SCK_PIN, HIGH);
  delayMicroseconds(1);
  digitalWrite(HX711_SCK_PIN, LOW);
  delayMicroseconds(1);

  if (data & 0x800000UL) {
    data |= 0xFF000000UL; // Sign-extend 24-bit two's complement
  }
  value = (long)data;
  return true;
}

bool tareHX711(int samples = 20) {
  long sum = 0;
  int count = 0;
  uint32_t startMs = millis();
  while (count < samples && (millis() - startMs) < 1500) {
    long v = 0;
    if (readHX711Raw(v)) {
      sum += v;
      count++;
    }
    delay(10);
  }
  if (count > 0) {
    hx711Offset = sum / count;
    hx711Ready = true;
    return true;
  }
  return false;
}

void calibrateHX711WithMass(float referenceGrams) {
  if (referenceGrams <= 0.0f) return;
  long sum = 0;
  int count = 0;
  uint32_t startMs = millis();
  while (count < 20 && (millis() - startMs) < 1500) {
    long v = 0;
    if (readHX711Raw(v)) {
      sum += v;
      count++;
    }
    delay(10);
  }
  if (count > 0) {
    float avg = (float)(sum / count) - (float)hx711Offset;
    if (fabsf(avg) > 10.0f) {
      hx711ScaleCountsPerGram = avg / referenceGrams;
      Serial.printf("# HX711 calibrated: scale=%.3f counts/g (ref=%.1fg)\n", hx711ScaleCountsPerGram, referenceGrams);
    }
  }
}

// ---------------- OLED & Buzzer Feedback ----------------
void triggerBuzzer(uint32_t durationMs) {
  digitalWrite(BUZZER_PIN, HIGH);
  buzzerOffMs = millis() + durationMs;
}

void updateOLED(float forceN) {
  if (!oledReady) return;
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 0);
  display.println("MF-TCAN Physio Coach");
  display.drawLine(0, 10, 127, 10, SSD1306_WHITE);
  display.setCursor(0, 14);
  display.printf("Form: %s\n", lastFormClass.c_str());
  display.printf("Force: %.1fN (%s)\n", forceN, lastForceStatus.c_str());
  display.printf("Reps: %d  Conf: %d%%\n", lastRepCount, lastConfPct);
  display.printf("Angle: %.1f deg\n", pitchDeg);
  display.display();
}

void handleSerialCommand(const String &cmd) {
  if (cmd == "TARE") {
    bool ok = tareHX711();
    Serial.println(ok ? "# HX711 tared" : "# HX711 tare failed");
  } else if (cmd.startsWith("CAL:")) {
    float grams = cmd.substring(4).toFloat();
    calibrateHX711WithMass(grams);
  } else if (cmd == "CAL_IMU") {
    calibrateIMU();
    Serial.println("# IMU calibrated");
  } else if (cmd == "MODE_JSON") {
    outputJson = true;
  } else if (cmd == "MODE_CSV") {
    outputJson = false;
  } else if (cmd.startsWith("FB:")) {
    // Format: FB:CLASS|FORCE_STATUS|REP|CONF
    String body = cmd.substring(3);
    int p1 = body.indexOf('|');
    int p2 = body.indexOf('|', p1 + 1);
    int p3 = body.indexOf('|', p2 + 1);
    if (p1 > 0 && p2 > p1 && p3 > p2) {
      lastFormClass = body.substring(0, p1);
      lastForceStatus = body.substring(p1 + 1, p2);
      lastRepCount = body.substring(p2 + 1, p3).toInt();
      lastConfPct = body.substring(p3 + 1).toInt();
      if (lastFormClass != "Correct_Form" && lastFormClass != "Ready") {
        triggerBuzzer(140);
      } else if (lastForceStatus == "Excessive_Force") {
        triggerBuzzer(250);
      }
      updateOLED(lastValidForceN);
    }
  }
}

void pollSerialCommands() {
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n') {
      serialRxBuffer.trim();
      if (serialRxBuffer.length() > 0) {
        handleSerialCommand(serialRxBuffer);
      }
      serialRxBuffer = "";
    } else if (c != '\r') {
      serialRxBuffer += c;
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(300);

  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);
  pinMode(HX711_DT_PIN, INPUT);
  pinMode(HX711_SCK_PIN, OUTPUT);
  digitalWrite(HX711_SCK_PIN, LOW);

  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(400000);

  // 1. Initial I2C device detection
  Serial.println("# Scanning I2C bus (SDA=21, SCL=22)...");
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.printf("# I2C device detected at 0x%02X\n", addr);
    }
  }

  // 2. Initialize OLED
  oledReady = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
  if (oledReady) {
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(0, 0);
    display.println("MF-TCAN Initializing");
    display.display();
  }

  // 3. Initialize & calibrate MPU6050
  mpuReady = initMPU();
  if (mpuReady) {
    Serial.printf("# MPU initialized at 0x%02X (WHO_AM_I=0x%02X)\n", mpuAddr, mpuWhoAmI);
    calibrateIMU(150);
  } else {
    Serial.println("# ERROR: MPU6050 not detected");
  }

  // 4. Tare HX711 load cell
  if (tareHX711(20)) {
    Serial.printf("# HX711 ready (offset=%ld)\n", hx711Offset);
  } else {
    Serial.println("# WARN: HX711 not detected; force will report 0.0N");
  }

  Serial.println("timestamp_ms,ax,ay,az,gx,gy,gz,pitch_deg,roll_deg,force_n,sensor_ok");
  lastFilterUs = micros();
  nextSampleUs = micros();
}

void loop() {
  pollSerialCommands();

  if (buzzerOffMs > 0 && millis() >= buzzerOffMs) {
    digitalWrite(BUZZER_PIN, LOW);
    buzzerOffMs = 0;
  }

  uint32_t nowUs = micros();
  if ((int32_t)(nowUs - nextSampleUs) < 0) {
    return;
  }
  nextSampleUs += SAMPLE_PERIOD_US;

  float ax = 0, ay = 0, az = 0, gx = 0, gy = 0, gz = 0;
  bool imuOk = mpuReady && readMPURaw(ax, ay, az, gx, gy, gz);
  if (imuOk) {
    ax -= axBias; ay -= ayBias; az -= azBias;
    gx -= gxBias; gy -= gyBias; gz -= gzBias;

    float dt = (nowUs - lastFilterUs) * 1e-6f;
    if (dt <= 0.0f || dt > 0.2f) dt = 1.0f / SAMPLE_RATE_HZ;
    lastFilterUs = nowUs;

    float accelPitch = atan2f(ay, sqrtf(ax * ax + az * az)) * RAD_TO_DEG;
    float accelRoll  = atan2f(-ax, az) * RAD_TO_DEG;
    pitchDeg = COMP_ALPHA * (pitchDeg + gx * dt) + (1.0f - COMP_ALPHA) * accelPitch;
    rollDeg  = COMP_ALPHA * (rollDeg + gy * dt) + (1.0f - COMP_ALPHA) * accelRoll;
  }

  // Non-blocking HX711 read with missing-data hold
  long rawLoad = 0;
  bool forceOk = false;
  if (hx711Ready && readHX711Raw(rawLoad)) {
    float massGrams = (float)(rawLoad - hx711Offset) / hx711ScaleCountsPerGram;
    float forceN = (massGrams / 1000.0f) * GRAVITY;
    if (forceN < 0.0f) forceN = 0.0f;
    if (forceN > 60.0f) forceN = 60.0f; // 5 kg load cell safety clamp
    lastValidForceN = forceN;
    hx711MissCount = 0;
    forceOk = true;
  } else if (hx711Ready && hx711MissCount < 5) {
    hx711MissCount++;
    forceOk = true; // Hold last valid force briefly between 80 SPS conversions
  }

  int sensorOk = (imuOk && (forceOk || !hx711Ready)) ? 1 : 0;
  uint32_t tsMs = millis();

  if (outputJson) {
    Serial.printf(
      "{\"timestamp_ms\":%lu,\"ax\":%.4f,\"ay\":%.4f,\"az\":%.4f,\"gx\":%.4f,\"gy\":%.4f,\"gz\":%.4f,\"pitch_deg\":%.2f,\"roll_deg\":%.2f,\"force_n\":%.3f,\"sensor_ok\":%d}\n",
      tsMs, ax, ay, az, gx, gy, gz, pitchDeg, rollDeg, lastValidForceN, sensorOk
    );
  } else {
    Serial.printf(
      "%lu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.3f,%d\n",
      tsMs, ax, ay, az, gx, gy, gz, pitchDeg, rollDeg, lastValidForceN, sensorOk
    );
  }
}
