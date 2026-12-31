#include <math.h>
#include "Arduino_BMI270_BMM150.h"

const uint32_t SAMPLE_RATE_HZ = 100;
const uint32_t SAMPLE_PERIOD_US = 1000000UL / SAMPLE_RATE_HZ;
const int WINDOW_SIZE = 50;

float magBuffer[WINDOW_SIZE];
int sampleIndex = 0;
uint32_t lastSampleUs = 0;
float latestPitchDeg = 0.0f;

void setup() {
  Serial.begin(115200);
  while (!Serial) {
    ;
  }

  if (!IMU.begin()) {
    Serial.println("Failed to initialize BMI270/BMM150 IMU!");
    while (true) {
      ;
    }
  }

  Serial.println("mean_g,rms_g,std_g,pk2pk_g,pitch_deg");
  lastSampleUs = micros();
}

void loop() {
  uint32_t nowUs = micros();

  if ((nowUs - lastSampleUs) >= SAMPLE_PERIOD_US) {
    lastSampleUs += SAMPLE_PERIOD_US;

    float ax = 0.0f;
    float ay = 0.0f;
    float az = 0.0f;

    if (IMU.accelerationAvailable()) {
      IMU.readAcceleration(ax, ay, az);

      float mag = sqrtf(ax * ax + ay * ay + az * az);
      magBuffer[sampleIndex] = mag;
      sampleIndex++;

      latestPitchDeg = atan2f(ax, sqrtf(ay * ay + az * az)) * 180.0f / 3.14159265f;

      if (sampleIndex >= WINDOW_SIZE) {
        float sum = 0.0f;
        float sumSq = 0.0f;
        float minVal = magBuffer[0];
        float maxVal = magBuffer[0];

        for (int i = 0; i < WINDOW_SIZE; i++) {
          float v = magBuffer[i];
          sum += v;
          sumSq += v * v;
          if (v < minVal) minVal = v;
          if (v > maxVal) maxVal = v;
        }

        float meanVal = sum / WINDOW_SIZE;
        float rmsVal = sqrtf(sumSq / WINDOW_SIZE);

        float varSum = 0.0f;
        for (int i = 0; i < WINDOW_SIZE; i++) {
          float diff = magBuffer[i] - meanVal;
          varSum += diff * diff;
        }
        float stdVal = sqrtf(varSum / WINDOW_SIZE);
        float pk2pkVal = maxVal - minVal;

        Serial.print(meanVal, 4);
        Serial.print(",");
        Serial.print(rmsVal, 4);
        Serial.print(",");
        Serial.print(stdVal, 4);
        Serial.print(",");
        Serial.print(pk2pkVal, 4);
        Serial.print(",");
        Serial.println(latestPitchDeg, 2);

        sampleIndex = 0;
      }
    }
  }
}
