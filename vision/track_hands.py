"""Hand tracking with MediaPipe. The grab point is midway between thumb tip and index fingertip."""
import os
os.environ.setdefault("GLOG_minloglevel", "2")
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from common import ROOT

WRIST, THUMB, INDEX = 0, 4, 8


class HandTracker:
    def __init__(self):
        self.lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ROOT / "models/hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3, min_tracking_confidence=0.3))

    def step(self, bgr, t_ms):
        """-> 3x2 array (wrist, thumb tip, index tip) in pixels of `bgr`, or NaNs."""
        r = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), int(t_ms))
        if not r.hand_landmarks:
            return np.full((3, 2), np.nan)
        h, w = bgr.shape[:2]
        return np.array([[r.hand_landmarks[0][i].x * w, r.hand_landmarks[0][i].y * h] for i in (WRIST, THUMB, INDEX)])

    def close(self):
        self.lm.close()
