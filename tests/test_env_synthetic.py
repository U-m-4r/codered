"""Environment check for the laptop vision stack, using a synthetic scene.

Renders a top-down 60 x 40 cm table with 4 ArUco markers and red/green/blue cubes at known positions,
warps it with a perspective transform (like a tilted phone camera), then:
  1. detects the markers and computes the pixel -> table homography,
  2. finds each cube by HSV color,
  3. maps cube centroids back to table centimetres and compares with ground truth.
Also confirms the MediaPipe hand landmarker loads and runs.
"""
import json, os, time
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PX_PER_CM = 10
W_CM, H_CM = 60, 40
MARKER_CM = 6
CUBES_CM = {"red": (14.0, 28.0), "green": (41.0, 10.0), "blue": (27.0, 20.0)}
BGR = {"red": (0, 0, 220), "green": (0, 190, 0), "blue": (220, 0, 0)}
HSV_RANGES = {"red": [((0, 120, 80), (10, 255, 255)), ((170, 120, 80), (180, 255, 255))],
              "green": [((45, 120, 80), (75, 255, 255))], "blue": [((105, 120, 80), (130, 255, 255))]}
result = {"test": "vision_env_synthetic"}

# ---- 1. render top-down table (with a white margin) --------------------------
margin = 100
top = np.full((H_CM * PX_PER_CM + 2 * margin, W_CM * PX_PER_CM + 2 * margin, 3), 235, np.uint8)
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
m = MARKER_CM * PX_PER_CM
corners_cm = {0: (0, 0), 1: (W_CM - MARKER_CM, 0), 2: (W_CM - MARKER_CM, H_CM - MARKER_CM), 3: (0, H_CM - MARKER_CM)}
for mid, (x, y) in corners_cm.items():
    top[margin + y * PX_PER_CM: margin + y * PX_PER_CM + m, margin + x * PX_PER_CM: margin + x * PX_PER_CM + m] = \
        cv2.cvtColor(cv2.aruco.generateImageMarker(d, mid, m), cv2.COLOR_GRAY2BGR)
for c, (x, y) in CUBES_CM.items():
    cx, cy, h = margin + int(x * PX_PER_CM), margin + int(y * PX_PER_CM), 25
    cv2.rectangle(top, (cx - h, cy - h), (cx + h, cy + h), BGR[c], -1)

# ---- 2. simulate a tilted camera ----------------------------------------------
hgt, wid = top.shape[:2]
src = np.float32([[0, 0], [wid, 0], [wid, hgt], [0, hgt]])
dst = np.float32([[120, 60], [wid - 60, 20], [wid + 40, hgt + 30], [-20, hgt - 10]])
cam = cv2.warpPerspective(top, cv2.getPerspectiveTransform(src, dst), (wid + 100, hgt + 60), borderValue=(90, 90, 90))
os.makedirs(os.path.join(ROOT, "tests", "out"), exist_ok=True)
cv2.imwrite(os.path.join(ROOT, "tests", "out", "synthetic_camera_view.png"), cam)

# ---- 3. detect markers -> homography (marker centres -> table cm) -------------
t0 = time.time()
mc, ids, _ = cv2.aruco.ArucoDetector(d).detectMarkers(cam)
ids = ids.ravel().tolist() if ids is not None else []
result["markers_found"] = sorted(ids)
img_pts, tab_pts = [], []
for c, i in zip(mc, ids):
    img_pts.append(c[0].mean(axis=0))
    x, y = corners_cm[i]
    tab_pts.append((x + MARKER_CM / 2, y + MARKER_CM / 2))
H, _ = cv2.findHomography(np.float32(img_pts), np.float32(tab_pts))

# ---- 4. color segmentation -> centroids -> table cm ---------------------------
hsv = cv2.cvtColor(cam, cv2.COLOR_BGR2HSV)
errors = {}
for c, ranges in HSV_RANGES.items():
    mask = sum(cv2.inRange(hsv, np.array(lo), np.array(hi)) for lo, hi in ranges)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = max(cnts, key=cv2.contourArea)
    mo = cv2.moments(big)
    px = np.float32([[[mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]]]])
    est = cv2.perspectiveTransform(px, H)[0, 0]
    errors[c] = round(float(np.hypot(*(est - np.array(CUBES_CM[c])))), 2)
result["cube_position_error_cm"] = errors
result["max_error_cm"] = max(errors.values())
result["pipeline_ms"] = round((time.time() - t0) * 1000, 1)

# ---- 5. MediaPipe hand landmarker loads and runs ------------------------------
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=os.path.join(ROOT, "models", "hand_landmarker.task")), num_hands=2))
r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)))
result["mediapipe_ok"] = True
result["hands_in_synthetic_image"] = len(r.hand_landmarks)

result["versions"] = {"opencv": cv2.__version__, "mediapipe": mp.__version__, "numpy": np.__version__}
result["status"] = "PASS" if len(ids) == 4 and result["max_error_cm"] < 1.0 else "FAIL"
print(json.dumps(result, indent=2))
json.dump(result, open(os.path.join(ROOT, "tests", "out", "vision_env_result.json"), "w"), indent=2)
