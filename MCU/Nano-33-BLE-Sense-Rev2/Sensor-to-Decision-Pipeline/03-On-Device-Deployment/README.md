# 03 — On-Device Deployment (Q16.16 Fixed-Point)

On-device inference sketch for the Arduino Nano 33 BLE Sense Rev2 (`Arduino_BMI270_BMM150`), implementing the 3-class `LogisticRegression` classifier (`idle`, `motion`, `tilt`) in Q16.16 fixed-point arithmetic.

## Demo
- **Serial Monitor capture:** https://www.youtube.com/watch?v=h79E5MlfwVw
- Shows live `pred_class`, `infer_us`, `mean_g`, `rms_g`, `std_g`, `pk2pk_g`, and `pitch_deg` transitions across `idle`, `tilt`, and `motion` (screen recording only; no external hardware video).

## Implementation Notes
- **Model parameters:** Baked in from `02-Offline-Classifier/model_export.json` (`StandardScaler` + `LogisticRegression` fitted on all 9 sessions).
- **Fixed-point math:** Q16.16 scaling with 64-bit intermediate products (`int64_t`) before shifting to avoid intermediate overflow.
- **Memory & timing:** Static buffers with zero heap allocation in `loop()`; typical inference latency is ~31–32 µs (49 µs max spike observed during capture).

## File
- `deploy_q16_classifier.ino` — 100 Hz IMU sampling, 50-sample window features, Q16.16 forward pass, and CSV serial output.
