// Live USB mode uses the same strict CSV stream as data collection.
// The Python SerialTransport converts each row into the shared sensor pipeline.
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Wire.h>
Adafruit_MPU6050 mpu;
constexpr uint16_t RATE = 50;
uint32_t due;
void setup(){Serial.begin(115200);Wire.begin(21,22);if(!mpu.begin(0x68,&Wire)){while(true)delay(1000);}mpu.setAccelerometerRange(MPU6050_RANGE_8_G);mpu.setGyroRange(MPU6050_RANGE_500_DEG);due=micros();}
void loop(){if((int32_t)(micros()-due)<0)return;due+=1000000UL/RATE;sensors_event_t a,g,t;if(!mpu.getEvent(&a,&g,&t))return;Serial.printf("%lu,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n",millis(),a.acceleration.x,a.acceleration.y,a.acceleration.z,g.gyro.x*RAD_TO_DEG,g.gyro.y*RAD_TO_DEG,g.gyro.z*RAD_TO_DEG);}

