"""
Collect training images from the webcam, one folder per class.

Run:  python collect_data.py
Keys (press once to START auto-capture, press again to STOP):
  1 = phone        2 = face_front    3 = face_left
  4 = face_right   5 = face_up       6 = face_down
  q = quit
Images are saved to data/raw/<class>/ (not mirrored).
Run it from the project root:  python scripts/collect_data.py
Tip: move your head/phone a little between shots so images are not identical.
"""
import os
import time

import cv2

CLASSES = {
    ord("1"): "phone",
    ord("2"): "face_front",
    ord("3"): "face_left",
    ord("4"): "face_right",
    ord("5"): "face_up",
    ord("6"): "face_down",
}
INTERVAL = 0.5  # seconds between saved images (2 images/sec)
OUT = "data/raw"


def count(cls):
    d = os.path.join(OUT, cls)
    return len(os.listdir(d)) if os.path.isdir(d) else 0


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Cannot open camera")
    active, last = None, 0.0
    session = str(int(time.time()))  # keeps file names unique across runs

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        if active and now - last >= INTERVAL:
            os.makedirs(os.path.join(OUT, active), exist_ok=True)
            n = count(active)
            cv2.imwrite(os.path.join(OUT, active, f"{active}_{session}_{n:04d}.jpg"), frame)
            last = now

        view = frame.copy()
        status = f"RECORDING: {active}" if active else "idle - press 1..6"
        cv2.putText(view, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 255) if active else (0, 200, 0), 2)
        for i, cls in enumerate(CLASSES.values()):
            cv2.putText(view, f"{i + 1} {cls}: {count(cls)}", (10, 60 + 24 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Collect data", view)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k in CLASSES:
            cls = CLASSES[k]
            active = None if active == cls else cls

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
