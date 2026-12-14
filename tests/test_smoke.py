"""
Final check before publishing the project.

Run from the project root (stop `python src/app.py` first, it holds the camera):
    python tests/test_smoke.py
    python tests/test_smoke.py --skip-camera      # when no camera is available

It checks: required files, leftovers, secrets, the model, the verdict rules,
the exam logic, the web routes and the camera. Also works with pytest.
"""
import os
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CLASSES = {"phone", "face_front", "face_left", "face_right", "face_up", "face_down"}


# ---------------------------------------------------------------- files
def test_required_files():
    required = [
        "src/app.py", "src/detector.py", "src/verdict.py", "src/live_detect.py",
        "src/templates/index.html", "src/templates/exam.html", "src/static/style.css",
        "scripts/collect_data.py", "models/best.pt",
        "requirements.txt", "README.md", ".gitignore",
    ]
    missing = [p for p in required if not (ROOT / p).is_file()]
    assert not missing, f"missing files: {missing}"


def test_requirements_not_empty():
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for name in ("ultralytics", "opencv-python", "flask"):
        assert name in text, f"{name} is missing from requirements.txt"


def test_no_leftovers():
    leftovers = [p for p in ("src/templates/monitor.html", "src/live_detect_old.py")
                 if (ROOT / p).exists()]
    assert not leftovers, f"delete these old files: {leftovers}"


def test_gitignore_content():
    text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for entry in ("venv/", "data/", "__pycache__/", ".env"):
        assert entry in text, f".gitignore does not contain {entry}"


def test_no_secrets_in_files():
    pattern = re.compile(r"""api[_-]?key\s*[=:]\s*["'][A-Za-z0-9_\-]{12,}["']""", re.I)
    skip = {"venv", ".venv", ".git", "data", "models", "__pycache__", "runs", "evidence"}
    hits = []
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in skip]
        for name in files:
            if name.endswith((".py", ".md", ".txt", ".html", ".css", ".yaml", ".yml",
                              ".json", ".env", ".cfg", ".ini", ".ipynb")):
                path = Path(folder) / name
                try:
                    if pattern.search(path.read_text(encoding="utf-8", errors="ignore")):
                        hits.append(str(path.relative_to(ROOT)))
                except OSError:
                    pass
    assert not hits, f"possible API key found in: {hits}. Remove it before publishing."


# ---------------------------------------------------------------- model
def test_model_loads_and_runs():
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(str(ROOT / "models" / "best.pt"))
    names = set(model.names.values())
    assert names == CLASSES, f"unexpected classes: {names}"

    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    model.predict(frame, imgsz=640, device="cpu", verbose=False)       # warm-up
    t0 = time.time()
    for _ in range(3):
        model.predict(frame, imgsz=640, device="cpu", verbose=False)
    ms = (time.time() - t0) / 3 * 1000
    print(f"      inference: {ms:.0f} ms per frame on CPU")
    assert ms < 1500, f"inference is very slow ({ms:.0f} ms)"


# ---------------------------------------------------------------- logic
def test_verdict_rules():
    from verdict import ExamStats, Rules

    def run(seq, dt=0.1):
        s = ExamStats(Rules())
        for direction, phone, close in seq:
            s.update(dt, direction, phone, close)
        return s.result(len(seq) * dt)

    front = ("face_front", False, False)
    assert run([front] * 150)["verdict"] == "clear"
    assert run([front] * 50 + [("face_front", True, False)] * 15 + [front] * 85)["verdict"] == "suspicious"
    assert run([("face_left", False, False)] * 35 + [front] * 115)["verdict"] == "suspicious"
    assert run(([("face_left", False, False)] * 10 + [front] * 20) * 2)["verdict"] == "clear"
    assert run(([("face_right", False, False)] * 20 + [front] * 10) * 3)["verdict"] == "suspicious"
    assert run([(None, False, False)] * 45 + [front] * 105)["verdict"] == "suspicious"
    close = run([("face_right", False, True)] * 80 + [front] * 70)
    assert close["verdict"] == "clear" and close["notes"], "too-close frames must not count as cheating"


def test_exam_session_logic():
    import numpy as np
    import app as A

    clock = {"t": 100.0}
    old_clock = A.clock
    A.clock = lambda: clock["t"]
    try:
        s = A.Session(duration=2.0)
        frame = np.zeros((480, 640, 3), np.uint8)
        front = {"direction": "face_front", "phone": False, "fps": 9.0, "face_ratio": 0.5}

        s.begin()
        assert s.phase == "check"
        ok, _ = s.start_exam()
        assert not ok, "the exam must not start before the camera check passes"

        for _ in range(20):                       # 2 s of good frames
            clock["t"] += 0.1
            s.tick(frame, front, 0.1, clock["t"])
        assert all(s.checks.values()) and s.ready_for >= 1.5, s.checks
        ok, _ = s.start_exam()
        assert ok and s.phase == "exam"

        phone = {**front, "phone": True}
        for _ in range(30):
            clock["t"] += 0.1
            s.tick(frame, phone, 0.1, clock["t"])
            if s.phase == "done":
                break
        assert s.phase == "done", "the exam must end when the time is up"
        assert s.result["verdict"] == "suspicious" and s.evidence
    finally:
        A.clock = old_clock


def test_web_routes():
    import app as A

    c = A.app.test_client()
    for path in ("/", "/exam", "/status", "/static/style.css"):
        assert c.get(path).status_code == 200, path
    assert c.get("/monitor").status_code == 404
    assert c.post("/api/start", json={}).status_code == 409
    assert c.get("/api/result").status_code in (200, 404)
    html = c.get("/").get_data(as_text=True)
    assert "Start exam" in html and "Start monitoring" not in html


# ---------------------------------------------------------------- camera
def test_camera():
    import cv2

    cap = cv2.VideoCapture(0)
    try:
        assert cap.isOpened(), "cannot open the camera (close other apps, stop python src/app.py)"
        ok, frame = cap.read()
        assert ok and frame is not None, "the camera opened but returned no frame"
        print(f"      camera frame: {frame.shape[1]}x{frame.shape[0]}")
    finally:
        cap.release()


# ---------------------------------------------------------------- runner
def main():
    skip_camera = "--skip-camera" in sys.argv
    tests = [(n, f) for n, f in sorted(globals().items(), key=lambda kv: list(globals()).index(kv[0]))
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        if skip_camera and name == "test_camera":
            print(f"SKIP  {name}")
            continue
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:                      # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {e}")
            if not isinstance(e, AssertionError):
                traceback.print_exc()
    print("\nAll checks passed. Ready to publish." if not failed
          else f"\n{failed} check(s) failed. Fix them before publishing.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
