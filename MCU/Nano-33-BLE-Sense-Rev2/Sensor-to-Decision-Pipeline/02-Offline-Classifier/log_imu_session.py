import argparse
import csv
import re
import time
from pathlib import Path
import serial

# Matches optional Serial Monitor timestamps (e.g. "15:56:08.271 -> ") so only the CSV payload is parsed.
LINE_RE = re.compile(r"^(?:\d{2}:\d{2}:\d{2}(?:\.\d+)?\s*->\s*)?(.+)$")
# Task 1 emits 5 numeric features per window: mean_g, rms_g, std_g, pk2pk_g, pitch_deg.
EXPECTED_COLS = 5


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Log a labeled IMU feature session from the Arduino Nano 33 BLE Sense Rev2 to CSV."
    )
    parser.add_argument(
        "--port", required=True, help="Serial port (e.g. /dev/cu.usbmodem1101)"
    )
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--label", required=True, choices=["idle", "motion", "tilt"])
    parser.add_argument(
        "--session-id", required=True, help="Group ID for leakage-free CV (e.g. idle_s1)"
    )
    parser.add_argument(
        "--duration", type=float, default=60.0, help="Recording window in seconds"
    )
    parser.add_argument("--out-dir", default="data/sessions")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Keep label and session_id in the filename and columns so Task 2 can group sessions cleanly.
    out_path = out_dir / f"{args.label}_{args.session_id}.csv"

    fieldnames = [
        "mean_g",
        "rms_g",
        "std_g",
        "pk2pk_g",
        "pitch_deg",
        "label",
        "session_id",
    ]

    rows_written = 0
    # Use monotonic clock so wall-clock adjustments cannot skew the 60s capture window.
    start_time = time.monotonic()

    # Open port with a 1s read timeout so the loop still exits promptly if the board stalls.
    with serial.Serial(args.port, args.baud, timeout=1.0) as ser, out_path.open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        # Flush stale buffered lines from before the session started.
        ser.reset_input_buffer()

        print(
            f"Recording {args.label} ({args.session_id}) for {args.duration}s -> {out_path}"
        )
        while (time.monotonic() - start_time) < args.duration:
            raw = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw:
                continue

            match = LINE_RE.match(raw)
            payload = match.group(1).strip() if match else raw
            # Skip repeated headers if the board resets mid-capture.
            if payload.startswith("mean_g,"):
                continue

            # Drop malformed or partial serial lines rather than corrupting the session CSV.
            parts = [p.strip() for p in payload.split(",")]
            if len(parts) != EXPECTED_COLS:
                continue

            try:
                vals = [float(p) for p in parts]
            except ValueError:
                continue

            writer.writerow(
                {
                    "mean_g": vals[0],
                    "rms_g": vals[1],
                    "std_g": vals[2],
                    "pk2pk_g": vals[3],
                    "pitch_deg": vals[4],
                    "label": args.label,
                    "session_id": args.session_id,
                }
            )
            rows_written += 1

    print(f"Done. Saved {rows_written} windows to {out_path}")


if __name__ == "__main__":
    main()
