"""Hand tracking with MediaPipe. The grab point is midway between thumb tip and index fingertip.

Resting hands and bystanders are often in the picture too, so all hands are found and only the one working over the sheet or
the bins is reported (the one furthest toward the bins, if there are several)."""
import os
os.environ.setdefault("GLOG_minloglevel", "2")
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from common import CFG, ROOT, SCALE

WRIST, THUMB, INDEX = 0, 4, 8
MARGIN_CM = 12       # how far outside the sheet a hand still counts as working


class HandTracker:
    def __init__(self, cam):
        self.cam = cam
        self.lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ROOT / "models/hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_hands=3,
            min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3, min_tracking_confidence=0.3))

    def step(self, bgr, t_ms):
        """-> 3x2 array (wrist, thumb tip, index tip) in pixels of `bgr`, or NaNs."""
        r = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), int(t_ms))
        h, w = bgr.shape[:2]
        found = [np.array([[p[i].x * w, p[i].y * h] for i in (WRIST, THUMB, INDEX)]) for p in r.hand_landmarks]
        found = [f for f in found if self.working(f)]
        return max(found, key=lambda f: f[1:, 1].mean()) if found else np.full((3, 2), np.nan)

    def working(self, hand):
        x, y = self.cam.to_table(hand[1:].mean(0) / SCALE)
        return -MARGIN_CM < x < CFG["aruco"]["centre_distance_cm"]["id0_id1"] + MARGIN_CM and y > -MARGIN_CM

    def close(self):
        self.lm.close()
