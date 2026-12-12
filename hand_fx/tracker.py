"""and this finds your hands in each frame (MediaPipe) and keeps them steady.

The first time you run it, the hand model (about 8 MB) is downloaded into hand_fx/models/.
After that it works offline.
"""
import os
import ssl
import sys
import urllib.request

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from gestures import dist
from smoothing import OneEuro

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "models", "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")


def ensure_model(path=MODEL_PATH):
    """Return the path to the hand model, downloading it first if it is not there yet."""
    if os.path.exists(path):
        return path

    os.makedirs(os.path.dirname(path), exist_ok=True)
    print("Downloading the hand model (one time only)...")
    tmp = path + ".part"
    try:
        try:
            import certifi  # nicer certificates on some Python installs, but optional
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
        with urllib.request.urlopen(MODEL_URL, timeout=60, context=ctx) as r, open(tmp, "wb") as f:
            f.write(r.read())
        os.replace(tmp, path)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        sys.exit(
            f"\nCould not download the hand model ({e}).\n"
            f"Download it yourself and put it here:\n  {path}\n\n"
            f"  curl -L -o \"{path}\" {MODEL_URL}\n"
            "Or point to a copy you already have with --model /path/to/hand_landmarker.task"
        )
    return path


class HandTracker:
    """update(frame, t) returns {"L": landmarks or None, "R": landmarks or None}.

    L and R mean left and right *on the screen*, not which of your hands it is. That is
    what we want here, because the effects care about where things are in the picture.
    """

    def __init__(self, width, height, model_path=MODEL_PATH, smooth=2.0):
        self.W, self.H = width, height
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ensure_model(model_path)),
            num_hands=2,
            running_mode=vision.RunningMode.VIDEO,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.filters = {s: OneEuro(smooth, 0.02) for s in "LR"}
        self.last = {"L": None, "R": None}
        self.missed = {"L": 99, "R": 99}   # frames since we last saw each hand
        self._last_ms = -1

    def update(self, frame_bgr, t):
        # mediapipe wants timestamps that only go up, in whole milliseconds
        self._last_ms = max(int(t * 1000), self._last_ms + 1)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self._last_ms)

        hands = [np.array([[p.x * self.W, p.y * self.H] for p in h], np.float32)
                 for h in result.hand_landmarks]
        found = {"L": None, "R": None}

        if len(hands) == 2:
            hands.sort(key=lambda h: h[0, 0])       # leftmost wrist = left slot
            found["L"], found["R"] = hands
        elif len(hands) == 1:
            h = hands[0]
            recent = {s: self.last[s] for s in "LR"
                      if self.last[s] is not None and self.missed[s] < 15}
            if recent:   # same slot as the hand it is closest to
                slot = min(recent, key=lambda s: dist(recent[s][0], h[0]))
            else:
                slot = "L" if h[0, 0] < self.W / 2 else "R"
            found[slot] = h

        for s in "LR":
            if found[s] is not None:
                self.last[s] = self.filters[s](found[s], t)
                self.missed[s] = 0
            else:
                self.missed[s] += 1
                if self.missed[s] > 10:
                    self.filters[s].reset()

        # if a hand drops out for a frame or two, keep showing it where it was
        return {s: (self.last[s] if self.missed[s] <= 5 else None) for s in "LR"}
