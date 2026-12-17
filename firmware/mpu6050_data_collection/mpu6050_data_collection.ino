#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Wire.h>

Adafruit_MPU6050 mpu;
constexpr uint8_t MPU_ADDRESS = 0x68;
constexpr uint16_t SAMPLE_RATE_HZ = 50; // Supported targets: 20, 50, 100.
constexpr uint32_t PERIOD_US = 1000000UL / SAMPLE_RATE_HZ;
uint32_t nextSample = 0;

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);
  if (!mpu.begin(MPU_ADDRESS, &Wire)) { while (true) { delay(1000); } }
  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
  Serial.println("timestamp,ax,ay,az,gx,gy,gz");
  nextSample = micros();
}

void loop() {
  if ((int32_t)(micros() - nextSample) < 0) return;
  nextSample += PERIOD_US;
  sensors_event_t a, g, t;
  if (!mpu.getEvent(&a, &g, &t)) return;
  Serial.printf("%lu,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n", millis(), a.acceleration.x, a.acceleration.y, a.acceleration.z, g.gyro.x * RAD_TO_DEG, g.gyro.y * RAD_TO_DEG, g.gyro.z * RAD_TO_DEG);
}

