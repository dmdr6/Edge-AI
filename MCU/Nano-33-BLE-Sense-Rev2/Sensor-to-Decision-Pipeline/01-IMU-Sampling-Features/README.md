# 01 — IMU Sampling & Feature Extraction

Fixed-rate IMU sampling and window-level feature extraction for the Arduino Nano 33 BLE Sense Rev2 (`Arduino_BMI270_BMM150`).

## What It Does
- Samples acceleration at **100 Hz** using a `micros()` cadence.
- Accumulates **50-sample windows** (~0.5 s per window).
- Computes five features per window: `mean_g`, `rms_g`, `std_g`, `pk2pk_g`, and `pitch_deg`.
- Streams CSV feature lines over USB serial (`115200` baud) for offline logging.

## File
- `imu_features.ino` — Sampling loop, window statistics, and serial output.
