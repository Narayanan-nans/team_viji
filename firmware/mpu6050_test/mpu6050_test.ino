#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Wire.h>

Adafruit_MPU6050 mpu;
constexpr uint8_t SDA_PIN = 21;
constexpr uint8_t SCL_PIN = 22;
uint8_t mpuAddress = 0x68;
bool useDirectI2C = false;
uint8_t detectedWhoAmI = 0x00;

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

bool initDirectMPU(uint8_t addr) {
  if (!i2cWriteReg(addr, 0x6B, 0x00)) return false; // Wake up (PWR_MGMT_1)
  delay(100);
  if (!i2cWriteReg(addr, 0x1A, 0x04)) return false; // DLPF ~21 Hz (CONFIG)
  if (!i2cWriteReg(addr, 0x1B, 0x08)) return false; // Gyro +/-500 deg/s (GYRO_CONFIG)
  if (!i2cWriteReg(addr, 0x1C, 0x10)) return false; // Accel +/-8g (ACCEL_CONFIG)
  return true;
}

bool readDirectMPU(uint8_t addr, float &ax, float &ay, float &az, float &gx, float &gy, float &gz, float &tempC) {
  uint8_t raw[14];
  if (!i2cReadBytes(addr, 0x3B, raw, sizeof(raw))) return false;
  int16_t rawAx = (int16_t)((raw[0] << 8) | raw[1]);
  int16_t rawAy = (int16_t)((raw[2] << 8) | raw[3]);
  int16_t rawAz = (int16_t)((raw[4] << 8) | raw[5]);
  int16_t rawT  = (int16_t)((raw[6] << 8) | raw[7]);
  int16_t rawGx = (int16_t)((raw[8] << 8) | raw[9]);
  int16_t rawGy = (int16_t)((raw[10] << 8) | raw[11]);
  int16_t rawGz = (int16_t)((raw[12] << 8) | raw[13]);

  constexpr float GRAVITY = 9.80665f;
  ax = (rawAx / 4096.0f) * GRAVITY;
  ay = (rawAy / 4096.0f) * GRAVITY;
  az = (rawAz / 4096.0f) * GRAVITY;
  gx = (rawGx / 65.5f) * DEG_TO_RAD;
  gy = (rawGy / 65.5f) * DEG_TO_RAD;
  gz = (rawGz / 65.5f) * DEG_TO_RAD;
  if (detectedWhoAmI == 0x70 || detectedWhoAmI == 0x71 || detectedWhoAmI == 0x73) {
    tempC = (rawT / 333.87f) + 21.0f; // MPU6500 / MPU9250 / MPU9255 formula
  } else {
    tempC = (rawT / 340.0f) + 36.53f; // MPU6050 formula
  }
  return true;
}

void setup() {
  Serial.begin(115200);
  delay(300);
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);

  Serial.println("Checking I2C connection...");
  bool found = false;
  for (uint8_t addr : { (uint8_t)0x68, (uint8_t)0x69 }) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      mpuAddress = addr;
      found = true;
      Serial.printf("I2C device found at 0x%02X\n", addr);
      break;
    }
  }

  if (!found) {
    Serial.println("MPU6050 connection failed: no I2C device at 0x68 or 0x69 (check SDA=21, SCL=22, VCC, GND)");
    while (true) { delay(1000); }
  }

  if (i2cReadBytes(mpuAddress, 0x75, &detectedWhoAmI, 1)) {
    Serial.printf("WHO_AM_I register (0x75): 0x%02X\n", detectedWhoAmI);
  } else {
    Serial.println("Failed to read WHO_AM_I register (0x75)");
  }

  if (mpu.begin(mpuAddress, &Wire)) {
    mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
    mpu.setGyroRange(MPU6050_RANGE_500_DEG);
    mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
    Serial.println("MPU6050 connected (Adafruit driver)");
  } else if (initDirectMPU(mpuAddress)) {
    useDirectI2C = true;
    Serial.printf("MPU6050-compatible sensor connected via direct I2C (WHO_AM_I=0x%02X)\n", detectedWhoAmI);
  } else {
    Serial.println("MPU6050 connection failed");
    while (true) { delay(1000); }
  }
}

void loop() {
  float ax, ay, az, gx, gy, gz, tempC;
  if (useDirectI2C) {
    if (!readDirectMPU(mpuAddress, ax, ay, az, gx, gy, gz, tempC)) {
      Serial.println("MPU6050 sensor failure");
      delay(500);
      return;
    }
  } else {
    sensors_event_t acceleration, gyro, temperature;
    if (!mpu.getEvent(&acceleration, &gyro, &temperature)) {
      Serial.println("MPU6050 sensor failure");
      delay(500);
      return;
    }
    ax = acceleration.acceleration.x;
    ay = acceleration.acceleration.y;
    az = acceleration.acceleration.z;
    gx = gyro.gyro.x;
    gy = gyro.gyro.y;
    gz = gyro.gyro.z;
    tempC = temperature.temperature;
  }

  Serial.printf("ACC:\nX: %.3f\nY: %.3f\nZ: %.3f\n", ax, ay, az);
  Serial.printf("GYRO:\nX: %.3f\nY: %.3f\nZ: %.3f\n", gx, gy, gz);
  Serial.printf("TEMP: %.2f\n\n", tempC);
  delay(250);
}

