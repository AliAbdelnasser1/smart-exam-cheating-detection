# Smart Exam Cheating Detection

Real-time webcam monitoring that detects **mobile phones** and **head direction**
(front / left / right / up / down) with a single lightweight YOLO11n model.
It runs on an ordinary laptop CPU, no GPU required.

> The system **detects** suspicious cues (a phone in view, the head turned away).
> It does not decide whether a student is cheating; that judgement stays with a human proctor.

## Features
- One model, six classes: `phone`, `face_front`, `face_left`, `face_right`, `face_up`, `face_down`.
- Live webcam inference on CPU (about 8-9 FPS on an Intel Core i7-1165G7, 8 GB RAM).
- Direction smoothing (majority vote over recent frames) to remove flicker.
- Confidence threshold for side/up/down directions, so a weak guess counts as "front".
- Small model (about 5.5 MB).

## Model results
YOLO11n fine-tuned for 50 epochs on a self-collected dataset (about 1,060 images,
labeled on Roboflow, 3x augmentation on the training split).

| Metric (validation set, 207 images) | Value |
|---|---|
| Precision | 0.983 |
| Recall | 0.981 |
| mAP50 | 0.985 |
| mAP50-95 | 0.773 |

Validation frames come from the same recording sessions as the training frames, so these
numbers are optimistic. Live testing is the real check.

## Project structure
```
.
├── configs/            # settings (reserved)
├── data/               # raw images (not tracked by git)
├── docs/               # notes and progress log
├── models/
│   └── best.pt         # trained weights
├── scripts/
│   └── collect_data.py # capture training images from the webcam
├── src/
│   ├── detector.py     # detection + smoothing logic (shared)
│   ├── verdict.py      # rules that turn measurements into a verdict
│   ├── app.py          # web interface (Flask)
│   ├── live_detect.py  # plain OpenCV window
│   ├── templates/      # landing page and exam page
│   └── static/         # styles
├── tests/
├── requirements.txt
└── README.md
```

## Setup
Requires Python 3.10-3.12.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Usage

### Web interface: a simulated online exam (recommended for demos)
```bash
python src/app.py
```
Opens http://127.0.0.1:5000 and walks the student through:

1. **Landing page** with **Start exam**.
2. **Posture guide**: a figure and tips (sit upright, eyes level with the screen, an arm's length away, phone out of reach).
3. **Camera check**: the camera turns on and the page checks that the face is visible, the distance is right, the student looks straight and no phone is in view. **Start exam** unlocks when all pass.
4. **Exam**: a short sample exam with a countdown (15 s by default). The camera records in a small corner window.
5. **Result**: the camera closes and the page shows **Cheating suspected** or **No cheating detected**, the reasons, a timeline and snapshots as evidence.

The verdict is rule-based (see `src/verdict.py`). It says "Cheating suspected" if any of these hold:
a phone is visible for 1 s or more; the head stays turned away for 3 s in a row; the head is turned away
for 5 s in total; or no face is visible for 4 s. It is a demonstration aid, not a final judgement.

Because the classifier is less reliable when the face fills the frame, the page asks the student to
keep a distance (face height between 25% and 75% of the frame by default), and head direction is not
judged while the face is closer than that.

### Plain OpenCV window
```bash
python src/live_detect.py
```

Options (both commands):

| Option | Default | Meaning |
|---|---|---|
| `--model` | `models/best.pt` | path to the weights |
| `--cam` | `0` | camera index |
| `--conf` | `0.3` | minimum detection confidence |
| `--imgsz` | `640` | inference size (smaller is faster, a bit less accurate) |
| `--smooth` | `7` | frames used for the direction vote |
| `--dir-conf` | `0.6` | left/right/up/down below this confidence count as front |

`app.py` also accepts `--duration` (exam seconds, default 15), `--min-face` and `--max-face`
(allowed face height as a share of the frame height, default 0.25 and 0.75), `--port` (default 5000) and `--no-browser`.
The camera check shows the measured face size, so you can tune `--min-face` / `--max-face` for your seat.
In the OpenCV window, quit with `q`, `Esc`, or by closing the window.
In the web interface, the exam ends by itself (or press **Submit exam**).

The camera frame is deliberately **not mirrored**: the model was trained on un-mirrored
frames, so `face_right` means the person turned toward their own right.

## How the model was built
1. **Collect** images: `python scripts/collect_data.py` (keys 1-6 start/stop each class).
2. **Label** with bounding boxes on [Roboflow](https://roboflow.com) (face box with its direction, and a phone box).
3. **Version**: resize 640x640, brightness / blur / noise augmentation. No flips or rotations,
   because they would swap or distort the direction classes.
4. **Train** YOLO11n on Google Colab (T4 GPU), 50 epochs, about 25 minutes.
5. Copy `best.pt` into `models/`.

## Limitations
- The face is sometimes misread as turned when it is very close to the camera (few close-up training images). The exam page works around it with a distance check; adding close-up front images to the training data is the real fix.
- Detects head orientation, not eye gaze. Moving only the eyes is not detected.
- Trained on a small dataset from few people; accuracy can drop with new faces, lighting or camera angles.
- A phone held low or outside the camera view cannot be seen.

## Credits and licenses
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Dataset management and labeling: Roboflow.

## Authors
Add your name(s) and university here.
