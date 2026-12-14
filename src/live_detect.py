"""
Live detection in an OpenCV window (no browser).

Run from the project root:
    python src/live_detect.py
Options:
    --model models/best.pt   --cam 0   --conf 0.3   --imgsz 640
    --smooth 7      number of recent frames used to vote on the direction
    --dir-conf 0.6  left/right/up/down below this confidence count as face_front
    --swap-lr       swap the left/right names (normally NOT needed)

Keys: q or Esc = quit (closing the window with X also works).
Note: the frame is NOT mirrored on purpose. The model was trained on
un-mirrored frames, so mirroring would swap left and right.
"""
import argparse
from pathlib import Path

import cv2

from detector import Detector

ROOT = Path(__file__).resolve().parents[1]
WINDOW = "Live detection"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--smooth", type=int, default=7)
    ap.add_argument("--dir-conf", type=float, default=0.6)
    ap.add_argument("--swap-lr", action="store_true",
                    help="swap the left/right names (normally not needed)")
    args = ap.parse_args()

    try:
        detector = Detector(args.model, args.conf, args.imgsz, args.smooth,
                            args.dir_conf, args.swap_lr)
    except FileNotFoundError as e:
        raise SystemExit(str(e))

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit("Cannot open camera")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame, status = detector.process(frame)

        cv2.putText(frame, f"FPS {status['fps']:.1f}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Direction: {status['direction'] or 'no face'}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow(WINDOW, frame)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
