"""
Rule-based verdict for the exam demo.

During the exam the app measures, in seconds:
  - how long a phone was visible
  - how long the head was turned away (left / right / up / down), in total and in one go
  - how long no face was visible
and then applies the simple rules below. Change the numbers in `Rules` to make the
verdict stricter or more relaxed.
"""
from dataclasses import asdict, dataclass

AWAY = {"face_left", "face_right", "face_up", "face_down"}


@dataclass
class Rules:
    phone_seconds: float = 1.0      # phone visible at least this long
    away_streak: float = 3.0        # one continuous look-away at least this long
    away_total: float = 5.0         # total look-away time
    no_face_seconds: float = 4.0    # total time without a visible face


class ExamStats:
    def __init__(self, rules=None):
        self.rules = rules or Rules()
        self.phone = 0.0
        self.away = 0.0
        self.longest_away = 0.0
        self.no_face = 0.0
        self.too_close = 0.0
        self._streak = 0.0
        self._no_face_streak = 0.0
        self._streak_shot = False
        self._shots = {"phone": 0, "away": 0, "no_face": 0}

    def update(self, dt, direction, phone, too_close=False):
        """Add `dt` seconds of observation.

        Returns "phone", "away" or "no_face" when a evidence snapshot should be taken
        right now, otherwise None.
        """
        tag = None

        if phone:
            self.phone += dt
            if self.phone >= 0.5 and self._shots["phone"] < 1:
                self._shots["phone"] += 1
                tag = "phone"

        if direction is None:                       # no face
            self.no_face += dt
            self._no_face_streak += dt
            self._streak = 0.0
            self._streak_shot = False
            if self._no_face_streak >= 2.0 and self._shots["no_face"] < 1:
                self._shots["no_face"] += 1
                tag = tag or "no_face"
            return tag

        self._no_face_streak = 0.0
        if too_close:
            # the direction is unreliable when the face fills the frame: do not judge it
            self.too_close += dt
            self._streak = 0.0
            self._streak_shot = False
        elif direction in AWAY:
            self.away += dt
            self._streak += dt
            self.longest_away = max(self.longest_away, self._streak)
            if (self._streak >= 1.5 and not self._streak_shot
                    and self._shots["away"] < 2):
                self._streak_shot = True
                self._shots["away"] += 1
                tag = tag or "away"
        else:
            self._streak = 0.0
            self._streak_shot = False
        return tag

    def result(self, duration, interrupted=False):
        r = self.rules
        reasons = []
        if self.phone >= r.phone_seconds:
            reasons.append(f"A phone was visible for {self.phone:.1f} s.")
        if self.longest_away >= r.away_streak:
            reasons.append(f"The head stayed turned away for {self.longest_away:.1f} s in a row.")
        if self.away >= r.away_total:
            reasons.append(f"The head was turned away for {self.away:.1f} s in total.")
        if self.no_face >= r.no_face_seconds:
            reasons.append(f"No face was visible for {self.no_face:.1f} s.")

        notes = []
        if self.too_close >= 1.0:
            notes.append(f"You were very close to the camera for {self.too_close:.1f} s. "
                         "Head direction is not judged then.")
        if interrupted:
            notes.append("The exam ended early because the camera stream stopped.")

        return {
            "verdict": "suspicious" if reasons else "clear",
            "reasons": reasons,
            "notes": notes,
            "stats": {
                "duration": round(duration, 1),
                "away_total": round(self.away, 1),
                "away_longest": round(self.longest_away, 1),
                "phone": round(self.phone, 1),
                "no_face": round(self.no_face, 1),
                "too_close": round(self.too_close, 1),
            },
            "rules": asdict(r),
        }
