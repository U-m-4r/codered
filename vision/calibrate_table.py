"""Camera calibration from the 4 ArUco table markers.

Table frame (cm): origin = marker 0 centre, x -> marker 1, y -> marker 3 (toward the bins), height = up from table.
NOTE: x, y, height is a LEFT-handed frame. real2sim must flip one axis to get a right-handed simulator frame.

A full camera pose (not only a homography) is solved, so points at a known height can be located correctly.
Marker centres are fixed by measurement; each marker may be slightly rotated. Three visible markers are enough.
Run directly to estimate the focal length:  python vision/calibrate_table.py
"""
import json
import cv2
import numpy as np
from scipy.optimize import least_squares
from common import CALIB_FILE, CFG, RAW

_d = CFG["aruco"]["centre_distance_cm"]
CENTRES = {0: (0, 0), 1: (_d["id0_id1"], 0), 2: (_d["id3_id2"], _d["id0_id3"]), 3: (0, _d["id0_id3"])}
HALF = CFG["aruco"]["marker_square_cm"] / 2
SQUARE = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * HALF
_p = cv2.aruco.DetectorParameters()
_p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
_DET = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, CFG["aruco"]["dictionary"])), _p)


def find_markers(video, samples=25):
    """Median corner positions of each table marker over frames spread through the clip (camera is static)."""
    cap = cv2.VideoCapture(str(video))
    n, size = int(cap.get(7)), (int(cap.get(3)), int(cap.get(4)))
    seen = {i: [] for i in CENTRES}
    for k in np.linspace(0, n - 2, samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, img = cap.read()
        if not ok:
            continue
        corners, ids, _ = _DET.detectMarkers(img)
        for c, i in zip(corners, [] if ids is None else ids.ravel()):
            if int(i) in seen:
                seen[int(i)].append(c[0])
    return {i: np.median(v, 0).astype(float) for i, v in seen.items() if len(v) >= 3}, size


class Camera:
    """Pinhole camera over the table. Internally z = -height so the frame is right-handed."""

    def __init__(self, f, size, rvec, tvec, rms, markers):
        self.f, self.size, self.rms, self.markers = float(f), size, float(rms), markers
        self.K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
        self.rvec, self.tvec = np.asarray(rvec, float), np.asarray(tvec, float)
        self.R = cv2.Rodrigues(self.rvec)[0]
        self.centre = -self.R.T @ self.tvec

    def ray(self, uv):
        d = (self.R.T @ np.linalg.inv(self.K) @ np.append(uv, 1.0))
        return d / np.linalg.norm(d)

    def to_table(self, uv, height=0.0):
        """Full-resolution pixel -> table (x, y) cm, for a point known to be `height` cm above the table."""
        d = self.ray(uv)
        return (self.centre + d * ((-height - self.centre[2]) / d[2]))[:2]

    def to_pixel(self, x, y, height=0.0):
        p = self.K @ (self.R @ np.array([x, y, -height], float) + self.tvec)
        return p[:2] / p[2]

    def homography(self):
        """Table-plane cm -> pixels (3x3)."""
        H = self.K @ np.column_stack([self.R[:, 0], self.R[:, 1], self.tvec])
        return H / H[2, 2]


def solve(markers, size, f=None):
    ids = sorted(markers)
    if len(ids) < 3:
        raise ValueError(f"only {len(ids)} table markers visible")
    obs = np.concatenate([markers[i] for i in ids])
    f0 = f or size[0] * 0.8

    def world(yaw):
        pts = []
        for i, a in zip(ids, yaw):
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            pts.append(SQUARE @ rot.T + CENTRES[i])
        return np.column_stack([np.concatenate(pts), np.zeros(4 * len(ids))])

    def unpack(v):
        return (f or v[-1] * 1000), v[:3], v[3:6], v[6:6 + len(ids)]

    def residual(v):
        ff, r, t, yaw = unpack(v)
        K = np.array([[ff, 0, size[0] / 2], [0, ff, size[1] / 2], [0, 0, 1.0]])
        return (cv2.projectPoints(world(yaw), r, t, K, None)[0][:, 0] - obs).ravel()

    # marker corner order can start at any corner: pick each marker's starting quarter-turn from the pose of its centres
    K0 = np.array([[f0, 0, size[0] / 2], [0, f0, size[1] / 2], [0, 0, 1.0]])
    best = None
    for q in range(4):
        yaw0 = np.full(len(ids), q * np.pi / 2)
        ok, r, t = cv2.solvePnP(world(yaw0), obs, K0, None)
        if not ok:
            continue
        v0 = np.concatenate([r.ravel(), t.ravel(), yaw0, [] if f else [f0 / 1000]])
        s = least_squares(residual, v0, x_scale="jac", loss="soft_l1")
        if best is None or s.cost < best.cost:
            best = s
    ff, r, t, _ = unpack(best.x)
    rms = np.sqrt(np.mean(np.sum(residual(best.x).reshape(-1, 2) ** 2, 1)))
    return Camera(ff, size, r, t, rms, ids)


def calibrate(video):
    f = json.loads(CALIB_FILE.read_text())["focal_px"]
    markers, size = find_markers(video)
    return solve(markers, size, f)


if __name__ == "__main__":
    fs = []
    for v in sorted(RAW.glob("*.mp4")):
        m, size = find_markers(v)
        if len(m) == 4:
            cam = solve(m, size)
            fs.append(cam.f)
            print(v.stem, f"f={cam.f:.0f}px rms={cam.rms:.2f}px camera height={-cam.centre[2]:.0f}cm")
    CALIB_FILE.write_text(json.dumps({"focal_px": round(float(np.median(fs)), 1), "spread_px": round(float(np.std(fs)), 1),
                                      "clips_used": len(fs), "image_size": list(size), "model": "pinhole, centred, no distortion"}, indent=2))
    print(CALIB_FILE.read_text())
