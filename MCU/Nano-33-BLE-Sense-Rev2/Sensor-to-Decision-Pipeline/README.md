# Sensor-to-Decision Edge AI Pipeline (Arduino Nano 33 BLE Sense Rev2)

End-to-end 3-class motion classification pipeline (`idle`, `motion`, `tilt`) implemented from fixed-rate IMU sampling through grouped offline training and Q16.16 fixed-point deployment on the ARM Cortex-M4F microcontroller.

## Architecture
- **`01-IMU-Sampling-Features/`** — 100 Hz `Arduino_BMI270_BMM150` sampling, 50-sample windows (~0.5 s), and feature extraction (`mean_g`, `rms_g`, `std_g`, `pk2pk_g`, `pitch_deg`).
- **`02-Offline-Classifier/`** — Serial session logger (`log_imu_session.py`), session-grouped `StratifiedGroupKFold` training and export (`train.py`), evaluation metrics (`metrics_summary.txt`), exported parameters (`model_export.json`), and `data/sessions/`.
- **`03-On-Device-Deployment/`** — Zero-heap Q16.16 `LogisticRegression` inference sketch (`deploy_q16_classifier.ino`) and Serial Monitor demo documentation.

## Key Results
- **Dataset:** 1,069 windows across 9 sessions (3 sessions per class).
- **Grouped validation:** 87.84% overall out-of-fold accuracy (`StratifiedGroupKFold`: Fold 1 `0.9944`, Fold 2 `0.6657`, Fold 3 `0.9746`).
- **Primary error mode:** `tilt` windows misclassified as `idle` (117 windows) due to overlapping near-`1 g` magnitude statistics during steady tilt.
- **On-device latency:** ~31–32 µs typical Q16.16 forward pass (49 µs max spike observed in Serial Monitor capture).

## Demo Scope
Verification media uses Serial Monitor screen recordings of live `idle`, `tilt`, and `motion` transitions rather than external bench/camera footage.
