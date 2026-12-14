"""
Exam web app: landing page -> posture guide -> camera check -> timed exam -> result.

Run from the project root:
    python src/app.py
It opens http://127.0.0.1:5000. Everything runs on this computer; no video leaves it.

Options:
    --duration 15       exam length in seconds
    --min-face 0.25     smallest allowed face height (share of the frame height)
    --max-face 0.75     largest allowed face height (too close above this)
    --model --cam --conf --imgsz --smooth --dir-conf --swap-lr --port --no-browser
"""
import argparse
import threading
import time
import webbrowser
from collections import deque
from pathlib import Path

import cv2
from flask import Flask, Response, abort, jsonify, render_template, request

from detector import Detector
from verdict import ExamStats, Rules

ROOT = Path(__file__).resolve().parents[1]
app = Flask(__name__)
clock = time.monotonic

EVENT_TEXT = {
    "face_front": "Looking straight again",
    "face_left": "Head turned left",
    "face_right": "Head turned right",
    "face_up": "Head turned up",
    "face_down": "Head turned down",
    None: "Face not visible",
}
EVIDENCE_LABEL = {"phone": "Phone in view", "away": "Looking away",
                  "no_face": "Face not visible"}
HINTS = {
    "face": "No face found. Sit in front of the camera.",
    "close": "You are too close. Move back a little.",
    "far": "You are too far. Move a little closer.",
    "straight": "Look straight at the screen.",
    "phone": "Put your phone away.",
    "ok": "All good. You can start the exam.",
}
MAX_EVIDENCE = 4


class Session:
    """State of one exam attempt. Phases: idle -> check -> exam -> done."""

    def __init__(self, duration=15.0, min_face=0.25, max_face=0.75, rules=None):
        self.duration = duration
        self.min_face = min_face
        self.max_face = max_face
        self.rules = rules or Rules()
        self.gen = 0            # bumped on every new stream / stop => old streams exit
        self.running = False    # camera stream is active
        self.error = None
        self._reset()

    def _reset(self):
        self.phase = "idle"
        self.status = {"direction": None, "phone": False, "fps": 0.0, "face_ratio": None}
        self.ratio = None
        self.checks = {"face": False, "distance": False, "straight": False, "phone": True}
        self.hint = HINTS["face"]
        self.ready_for = 0.0
        self.events = deque(maxlen=60)
        self.evidence = []
        self.result = None
        self.stats = None
        self.t0 = 0.0
        self.finish_requested = False
        self.last_direction = "face_front"
        self.last_phone = False
        self.last_too_close = False

    # ----- lifecycle -----
    def begin(self):
        """A new camera stream started: go to the camera check."""
        self._reset()
        self.error = None
        self.running = True
        self.phase = "check"

    def start_exam(self, force=False):
        if self.phase != "check":
            return False, "The camera check is not running."
        if not force and self.ready_for < 1.0:
            return False, "The camera check has not passed yet."
        self.events.clear()
        self.evidence = []
        self.result = None
        self.stats = ExamStats(self.rules)
        self.finish_requested = False
        self.last_direction, self.last_phone, self.last_too_close = "face_front", False, False
        self.t0 = clock()
        self.phase = "exam"
        self._event("Exam started", 0.0)
        return True, ""

    def finalize(self, elapsed, interrupted=False):
        elapsed = min(max(elapsed, 0.0), self.duration)
        self.result = self.stats.result(elapsed, interrupted)
        self.phase = "done"

    def stream_ended(self):
        self.running = False
        if self.phase == "exam":
            self.finalize(clock() - self.t0, interrupted=True)
        elif self.phase == "check":
            self.phase = "idle"

    # ----- per frame -----
    def tick(self, frame, status, dt, now):
        self.status = status
        r = status["face_ratio"]
        if r is None:
            self.ratio = None
        else:
            self.ratio = r if self.ratio is None else 0.7 * self.ratio + 0.3 * r
        if self.phase == "check":
            self._check(status, dt)
        elif self.phase == "exam":
            self._exam(frame, status, dt, now)

    def _check(self, status, dt):
        d, r = status["direction"], self.ratio
        too_close = r is not None and r > self.max_face
        too_far = r is not None and r < self.min_face
        self.checks = {
            "face": d is not None,
            "distance": r is not None and not too_close and not too_far,
            "straight": d == "face_front",
            "phone": not status["phone"],
        }
        if d is None:
            self.hint = HINTS["face"]
        elif too_close:
            self.hint = HINTS["close"]
        elif too_far:
            self.hint = HINTS["far"]
        elif d != "face_front":
            self.hint = HINTS["straight"]
        elif status["phone"]:
            self.hint = HINTS["phone"]
        else:
            self.hint = HINTS["ok"]
        self.ready_for = self.ready_for + dt if all(self.checks.values()) else 0.0

    def _exam(self, frame, status, dt, now):
        elapsed = now - self.t0
        d = status["direction"]
        too_close = self.ratio is not None and self.ratio > self.max_face
        tag = self.stats.update(dt, d, status["phone"], too_close)

        if d != self.last_direction and not too_close:
            self.last_direction = d
            self._event(EVENT_TEXT.get(d, "Direction changed"), elapsed)
        if status["phone"] != self.last_phone:
            self.last_phone = status["phone"]
            self._event("Phone detected" if status["phone"] else "Phone no longer visible",
                        elapsed)
        if too_close != self.last_too_close:
            self.last_too_close = too_close
            if too_close:
                self._event("Very close to the camera", elapsed)

        if tag and len(self.evidence) < MAX_EVIDENCE:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                self.evidence.append({"label": EVIDENCE_LABEL[tag],
                                      "time": _mmss(elapsed), "jpg": buf.tobytes()})

        if elapsed >= self.duration or self.finish_requested:
            self.finalize(elapsed)

    def _event(self, text, elapsed):
        self.events.appendleft({"time": _mmss(elapsed), "text": text})

    # ----- JSON for the page -----
    def payload(self):
        elapsed = (clock() - self.t0) if self.phase == "exam" else 0.0
        remaining = max(self.duration - elapsed, 0.0) if self.phase == "exam" else self.duration
        return {
            "phase": self.phase, "running": self.running, "error": self.error,
            "direction": self.status["direction"], "phone": self.status["phone"],
            "fps": self.status["fps"],
            "face_ratio": None if self.ratio is None else round(self.ratio, 3),
            "min_face": self.min_face, "max_face": self.max_face,
            "checks": self.checks, "hint": self.hint,
            "ready_for": round(self.ready_for, 1),
            "duration": self.duration, "remaining": round(remaining, 1),
            "events": list(self.events)[:12],
        }

    def result_payload(self):
        if self.result is None:
            return None
        return {**self.result,
                "timeline": list(reversed(self.events)),
                "evidence": [{"label": e["label"], "time": e["time"],
                              "url": f"/evidence/{i}.jpg"}
                             for i, e in enumerate(self.evidence)]}


def _mmss(seconds):
    s = int(seconds)
    return f"{s // 60}:{s % 60:02d}"


S = Session()
CAM_LOCK = threading.Lock()
CONFIG = {"cam": 0, "detector": None}


def stream(gen_id):
    """MJPEG generator. Holds the camera until the exam ends or the viewer leaves."""
    with CAM_LOCK:
        if gen_id != S.gen:     # replaced by a newer request while waiting
            return
        cap = cv2.VideoCapture(CONFIG["cam"])
        if not cap.isOpened():
            S.error, S.running, S.phase = ("Cannot open the camera. "
                                           "Close other apps that use it."), False, "idle"
            return
        detector = CONFIG["detector"]
        detector.reset()
        S.begin()
        last = clock()
        try:
            while gen_id == S.gen:
                ok, frame = cap.read()
                if not ok:
                    S.error = "The camera stopped sending frames."
                    break
                now = clock()
                dt, last = min(now - last, 0.5), now
                frame, status = detector.process(frame)
                S.tick(frame, status, dt, now)
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                           + buf.tobytes() + b"\r\n")
                if S.phase == "done":   # exam finished: close the camera
                    break
        finally:
            cap.release()
            S.stream_ended()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/exam")
def exam():
    return render_template("exam.html")


@app.route("/video_feed")
def video_feed():
    S.gen += 1
    S.error = None
    return Response(stream(S.gen),
                    mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-store"})


@app.route("/status")
def status():
    return jsonify(S.payload())


@app.route("/api/start", methods=["POST"])
def api_start():
    force = bool((request.get_json(silent=True) or {}).get("force"))
    ok, message = S.start_exam(force)
    return (jsonify(ok=True), 200) if ok else (jsonify(ok=False, error=message), 409)


@app.route("/api/finish", methods=["POST"])
def api_finish():
    if S.phase == "exam":
        S.finish_requested = True
    return ("", 204)


@app.route("/api/result")
def api_result():
    data = S.result_payload()
    if data is None:
        abort(404)
    return jsonify(data)


@app.route("/evidence/<int:index>.jpg")
def evidence(index):
    if not 0 <= index < len(S.evidence):
        abort(404)
    return Response(S.evidence[index]["jpg"], mimetype="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.route("/stop", methods=["POST"])
def stop():
    S.gen += 1
    return ("", 204)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--smooth", type=int, default=7)
    ap.add_argument("--dir-conf", type=float, default=0.6)
    ap.add_argument("--swap-lr", action="store_true")
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--min-face", type=float, default=0.25)
    ap.add_argument("--max-face", type=float, default=0.75)
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    print("Loading model...")
    try:
        CONFIG["detector"] = Detector(args.model, args.conf, args.imgsz, args.smooth,
                                      args.dir_conf, args.swap_lr)
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    CONFIG["cam"] = args.cam
    S.duration, S.min_face, S.max_face = args.duration, args.min_face, args.max_face

    url = f"http://127.0.0.1:{args.port}"
    print(f"Open {url}   (Ctrl+C to quit)")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=[url]).start()
    app.run(host="127.0.0.1", port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
