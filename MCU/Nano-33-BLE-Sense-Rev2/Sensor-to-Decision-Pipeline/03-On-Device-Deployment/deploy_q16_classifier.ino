#include <math.h>
#include <stdint.h>
#include "Arduino_BMI270_BMM150.h"

// Fixed-rate IMU cadence (100 Hz -> 10,000 us per sample) and 50-sample (~0.5 s) feature window
constexpr uint32_t SAMPLE_RATE_HZ = 100;
constexpr uint32_t SAMPLE_PERIOD_US = 1000000UL / SAMPLE_RATE_HZ;
constexpr int WINDOW_SIZE = 50;
constexpr int NUM_FEATURES = 5;
constexpr int NUM_CLASSES = 3;

// Q16.16 fixed-point format: 16 fractional bits (scale factor = 2^16 = 65536)
constexpr int FIXED_SHIFT = 16; // Q16.16
constexpr float FIXED_SCALE = 65536.0f;

static const char* const CLASS_NAMES[NUM_CLASSES] = {"idle", "motion", "tilt"};

// Exported from Task 2 (StandardScaler + LogisticRegression)
static const float SCALER_MEAN[NUM_FEATURES] = {
    1.21495f, 1.067187f, 0.128218f, 0.484195f, -0.259663f
};

static const float SCALER_SCALE[NUM_FEATURES] = {
    5.59507f, 0.158626f, 0.190893f, 0.719667f, 12.810273f
};

// Rows = classes [idle, motion, tilt], Cols = features [mean_g, rms_g, std_g, pk2pk_g, pitch_deg]
static const float MODEL_COEF[NUM_CLASSES][NUM_FEATURES] = {
    { 0.092765f,  0.621978f, -2.280792f, -2.366531f, -4.042592f},
    {-0.001835f,  0.073268f,  4.446274f,  4.611021f,  0.199408f},
    {-0.090933f, -0.695213f, -2.165340f, -2.244295f,  3.843178f}
};

static const float MODEL_INTERCEPT[NUM_CLASSES] = {
    -0.955917f, 3.200858f, -2.244723f
};

// Static window and timing state to avoid heap allocation during continuous inference
float magBuffer[WINDOW_SIZE];
int sampleIndex = 0;
uint32_t lastSampleUs = 0;
float latestPitchDeg = 0.0f;

// Convert a floating-point value to rounded Q16.16 fixed-point
static inline int32_t floatToFixed(float v) {
  return static_cast<int32_t>(lroundf(v * FIXED_SCALE));
}

// Multiply two Q16.16 values using a 64-bit intermediate to prevent overflow before shifting
static inline int32_t mulFixed(int32_t a, int32_t b) {
  int64_t prod = static_cast<int64_t>(a) * static_cast<int64_t>(b);
  return static_cast<int32_t>(prod >> FIXED_SHIFT);
}

// Standardize the 5 window features, compute Q16.16 class logits, and return the argmax index
int predictFixedPoint(const float features[NUM_FEATURES], int32_t outLogitsQ[NUM_CLASSES]) {
  int32_t scaledQ[NUM_FEATURES];

  // Apply the exact Task 2 training normalization: z = (x - mean_) / scale_
  for (int f = 0; f < NUM_FEATURES; f++) {
    float invScale = 1.0f / SCALER_SCALE[f];
    float z = (features[f] - SCALER_MEAN[f]) * invScale;
    scaledQ[f] = floatToFixed(z);
  }

  int bestClass = 0;
  int32_t bestLogit = INT32_MIN;

  for (int c = 0; c < NUM_CLASSES; c++) {
    // Accumulate in 64-bit fixed point before storing the Q16.16 logit
    int64_t acc = static_cast<int64_t>(floatToFixed(MODEL_INTERCEPT[c]));
    for (int f = 0; f < NUM_FEATURES; f++) {
      int32_t wQ = floatToFixed(MODEL_COEF[c][f]);
      acc += static_cast<int64_t>(mulFixed(wQ, scaledQ[f]));
    }
    int32_t logitQ = static_cast<int32_t>(acc);
    outLogitsQ[c] = logitQ;
    if (logitQ > bestLogit) {
      bestLogit = logitQ;
      bestClass = c;
    }
  }
  return bestClass;
}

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

  Serial.println("pred_class,infer_us,mean_g,rms_g,std_g,pk2pk_g,pitch_deg");
  lastSampleUs = micros();
}

void loop() {
  uint32_t nowUs = micros();

  // Advance the schedule with += so sample timing does not drift from execution jitter
  if ((nowUs - lastSampleUs) >= SAMPLE_PERIOD_US) {
    lastSampleUs += SAMPLE_PERIOD_US;

    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    if (IMU.accelerationAvailable()) {
      IMU.readAcceleration(ax, ay, az);

      // Acceleration magnitude and tilt-referenced pitch angle (degrees)
      float mag = sqrtf(ax * ax + ay * ay + az * az);
      magBuffer[sampleIndex++] = mag;
      latestPitchDeg = atan2f(ax, sqrtf(ay * ay + az * az)) * 180.0f / 3.14159265f;

      if (sampleIndex >= WINDOW_SIZE) {
        // Compute window statistics matching Task 1/Task 2 feature definitions
        float sum = 0.0f, sumSq = 0.0f;
        float minVal = magBuffer[0], maxVal = magBuffer[0];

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

        float features[NUM_FEATURES] = {meanVal, rmsVal, stdVal, pk2pkVal, latestPitchDeg};
        int32_t logitsQ[NUM_CLASSES] = {0};

        // Measure only the Q16.16 forward pass in microseconds
        uint32_t t0 = micros();
        int predIdx = predictFixedPoint(features, logitsQ);
        uint32_t inferUs = micros() - t0;

        Serial.print(CLASS_NAMES[predIdx]);
        Serial.print(",");
        Serial.print(inferUs);
        Serial.print(",");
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
