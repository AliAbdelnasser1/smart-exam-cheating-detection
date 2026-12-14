"""
Detection logic shared by the web app (app.py) and the command-line viewer (live_detect.py).

One YOLO model detects six classes: phone, face_front, face_left, face_right,
face_up, face_down. This class turns raw detections into a stable status:
  - the head direction, voted over the last few frames (no flicker)
  - whether a phone is in view
"""
import time
from collections import Counter, deque
from pathlib import Path

import cv2
from ultralytics import YOLO

SWAP_LR = {"face_left": "face_right", "face_right": "face_left"}

COLORS = {  # BGR
    "phone": (0, 0, 255),
    "face_front": (0, 200, 0),
    "face_left": (255, 150, 0),
    "face_right": (255, 0, 200),
    "face_up": (0, 200, 255),
    "face_down": (0, 120, 255),
}


def draw_box(frame, x1, y1, x2, y2, name, conf):
    color = COLORS.get(name, (255, 255, 255))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"{name} {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    top = max(y1 - th - 8, 0)
    cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + 8), color, -1)
    cv2.putText(frame, label, (x1 + 3, top + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


class Detector:
    def __init__(self, model_path, conf=0.3, imgsz=640, smooth=7,
                 dir_conf=0.6, swap_lr=False):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}\nPut best.pt inside the models/ folder.")
        self.model = YOLO(str(model_path))
        self.conf = conf
        self.imgsz = imgsz
        self.dir_conf = dir_conf
        self.swap_lr = swap_lr
        self.smooth = max(int(smooth), 1)
        self.reset()

    def reset(self):
        """Forget recent frames (call when a new session starts)."""
        self.history = deque(maxlen=self.smooth)        # face labels, None = no face
        self.phone_history = deque(maxlen=self.smooth)  # True/False per frame
        self._fps = 0.0
        self._last = time.time()

    def process(self, frame):
        """Draw boxes on `frame` (in place) and return (frame, status).

        status = {"direction": "face_left" | ... | None (no face),
                  "phone": bool, "fps": float,
                  "face_ratio": face height / frame height, or None}
        """
        res = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf,
                                 device="cpu", verbose=False)[0]

        phones, faces = [], []
        for b in res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            name = self.model.names[int(b.cls[0])]
            if self.swap_lr:
                name = SWAP_LR.get(name, name)
            item = (x1, y1, x2, y2, name, float(b.conf[0]))
            (faces if name.startswith("face_") else phones).append(item)

        for x1, y1, x2, y2, name, conf in phones:
            draw_box(frame, x1, y1, x2, y2, name, conf)

        # one examinee => the most confident face box only
        face = None
        if faces:
            face = max(faces, key=lambda f: f[5])
            name = face[4]
            # an unsure left/right/up/down is treated as looking straight
            if name != "face_front" and face[5] < self.dir_conf:
                name = "face_front"
            self.history.append(name)
        else:
            self.history.append(None)

        # vote over the last frames to remove flicker
        direction = Counter(self.history).most_common(1)[0][0]
        face_ratio = None
        if face is not None:
            x1, y1, x2, y2, raw_name, conf = face
            draw_box(frame, x1, y1, x2, y2, direction or raw_name, conf)
            face_ratio = round((y2 - y1) / max(frame.shape[0], 1), 3)

        self.phone_history.append(bool(phones))
        phone = sum(self.phone_history) > len(self.phone_history) / 2

        now = time.time()
        self._fps = 0.9 * self._fps + 0.1 * (1.0 / max(now - self._last, 1e-6))
        self._last = now

        return frame, {"direction": direction, "phone": phone,
                       "fps": round(self._fps, 1), "face_ratio": face_ratio}
