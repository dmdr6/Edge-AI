from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

# Directory containing per-session CSVs captured by log_imu_session.py
SESSION_DIR = Path("data/sessions")
# 5 window-level IMU features computed in Task 1 (100 Hz, 50-sample window)
FEATURE_COLS = ["mean_g", "rms_g", "std_g", "pk2pk_g", "pitch_deg"]
TARGET_COL = "label"
# Column identifying each recording session so all of its windows stay in either train or validation during CV
GROUP_COL = "session_id"


def load_sessions(session_dir: Path) -> pd.DataFrame:
    """Load and validate all session CSV files into a single feature table"""
    files = sorted(session_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {session_dir}")

    frames = [pd.read_csv(p) for p in files]
    df = pd.concat(frames, ignore_index=True)

    # Verify required schema before training so silent column mismatches cannot occur
    required = set(FEATURE_COLS + [TARGET_COL, GROUP_COL])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    return df.dropna(subset=list(required)).copy()


def main() -> None:
    df = load_sessions(SESSION_DIR)
    print(f"Loaded {len(df)} windows across {df[GROUP_COL].nunique()} sessions.")
    print(df.groupby([TARGET_COL, GROUP_COL]).size())

    # Use float32 to match embedded/fixed-point export precision expectations
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df[TARGET_COL].to_numpy()
    groups = df[GROUP_COL].to_numpy()
    
    # Use up to 3 folds, bounded by the fewest sessions in any class so every fold can hold out sessions per class
    min_sessions_per_class = df.groupby(TARGET_COL)[GROUP_COL].nunique().min()
    n_splits = int(min(3, min_sessions_per_class))
    if n_splits < 2:
        raise ValueError("Need at least 2 sessions per class for grouped cross-validation.")

    # StratifiedGroupKFold prevents window leakage across sessions while keeping all classes in validation
    cv = StratifiedGroupKFold(n_splits=n_splits)
    oof_pred = np.empty(len(y), dtype=y.dtype)
    fold_accs = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups=groups), start=1):
        # Fit StandardScaler strictly inside each fold to avoid validation-set leakage
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_val = scaler.transform(X[val_idx])

        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_train, y[train_idx])

        preds = clf.predict(X_val)
        oof_pred[val_idx] = preds
        acc = accuracy_score(y[val_idx], preds)
        fold_accs.append(acc)
        val_classes = sorted(np.unique(y[val_idx]).tolist())
        print(f"Fold {fold} accuracy: {acc:.4f} (val classes: {val_classes})")

    classes = sorted(np.unique(y).tolist())
    print(f"\nMean Fold Accuracy: {np.mean(fold_accs):.4f}")
    print(f"Overall Out-of-Fold Accuracy: {accuracy_score(y, oof_pred):.4f}")
    print("Classes:", classes)
    print("Confusion Matrix (rows=true, cols=pred):")
    print(confusion_matrix(y, oof_pred, labels=classes))
    print("\nClassification Report:")
    print(classification_report(y, oof_pred, labels=classes, digits=3))

    # Refit scaler and classifier on all sessions to export deployment parameters for next task
    final_scaler = StandardScaler()
    X_all_scaled = final_scaler.fit_transform(X)

    final_clf = LogisticRegression(max_iter=1000, random_state=42)
    final_clf.fit(X_all_scaled, y)

    print("\nExport for Task 3 (fitted on all sessions):")
    print("classes_:", final_clf.classes_.tolist())
    print("mean_:", np.round(final_scaler.mean_, 6).tolist())
    print("scale_:", np.round(final_scaler.scale_, 6).tolist())
    print("coef_:", np.round(final_clf.coef_, 6).tolist())
    print("intercept_:", np.round(final_clf.intercept_, 6).tolist())


if __name__ == "__main__":
    main()
