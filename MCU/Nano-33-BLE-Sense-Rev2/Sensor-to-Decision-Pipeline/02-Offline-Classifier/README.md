# 02 — Offline Classifier & Session Logging

Session CSV logger, grouped cross-validation trainer, evaluation summary, and exported model parameters for the 3-class IMU classifier (`idle`, `motion`, `tilt`).

## Dependencies

- Python 3 with `pyserial`, `numpy`, `pandas`, and `scikit-learn`.

## Workflow

1. Log labeled 60-second sessions into `data/sessions/`:
   ```bash
   python3 log_imu_session.py --port /dev/cu.usbmodem1101 --label idle --session-id idle_s1 --duration 60
   ```
2. Train and evaluate with session-grouped cross-validation:
   ```bash
   python3 train.py
   ```

## Dataset & Results

- **Dataset:** 1,069 windows across 9 sessions (3 sessions per class; left/right tilt angles and circular motion runs).
- **Validation:** StratifiedGroupKFold — 87.84% overall out-of-fold accuracy (Fold 1: 0.9944, Fold 2: 0.6657, Fold 3: 0.9746).
- **Error note:** Most errors are tilt windows predicted as idle (117 windows) because magnitude-based statistics stay near 1 g for both flat rest and steady tilt.

## Files

- `log_imu_session.py` — Serial logger with timestamp stripping and malformed-line filtering.
- `train.py` — Grouped CV evaluation and full-dataset `StandardScaler` + `LogisticRegression` export.
- `metrics_summary.txt` — Saved console metrics, confusion matrix, and classification report.
- `model_export.json` — Exported `classes_`, `mean_`, `scale_`, `coef_`, and `intercept_` used in Task 3.
- `data/sessions/` — Per-session CSV captures.
