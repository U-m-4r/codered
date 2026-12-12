"""Find the coloured bins once per clip and track each cube in every frame, by colour."""
import cv2
import numpy as np
from common import COLOURS, SCALE

# OpenCV hue ranges (0-180), measured from our footage
HUE = {"red": [(0, 5), (171, 180)], "green": [(34, 62)], "blue": [(90, 110)]}
MIN_S, MIN_V = {"red": 105, "green": 85, "blue": 85}, 45
MIN_CUBE_PX = 350     # half-res pixels; a full cube is about 2500-4000
K3 = np.ones((3, 3), np.uint8)


def colour_mask(hsv, colour):
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in HUE[colour]:
        m |= cv2.inRange(hsv, (lo, MIN_S[colour], MIN_V), (hi, 255, 255))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, K3)


def blobs(mask, min_area):
    n, lab, st, ct = cv2.connectedComponentsWithStats(mask)
    return [dict(label=i, area=int(st[i, 4]), x=int(st[i, 0]), y=int(st[i, 1]), w=int(st[i, 2]), h=int(st[i, 3]),
                 c=ct[i]) for i in range(1, n) if st[i, 4] >= min_area], lab


def find_bins(frames_hsv):
    """The biggest blob of each colour is its bin. Returns hull, centroid (half-res px) and a filled region mask."""
    bins = {}
    for c in COLOURS:
        votes = sum((colour_mask(h, c) > 0).astype(np.uint8) for h in frames_hsv)
        m = ((votes > len(frames_hsv) / 2) * 255).astype(np.uint8)
        bl, lab = blobs(cv2.morphologyEx(m, cv2.MORPH_CLOSE, K3), 5000)
        if not bl:
            raise ValueError(f"{c} bin not found")
        b = max(bl, key=lambda q: q["area"])
        pts = cv2.findContours((lab == b["label"]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
        hull = cv2.convexHull(pts)
        region = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(region, hull, 255)
        mo = cv2.moments(hull)
        bins[c] = dict(hull=hull[:, 0], centre_px=np.array([mo["m10"], mo["m01"]]) / mo["m00"],
                       region=cv2.dilate(region, np.ones((5, 5), np.uint8)))
    return bins


class CubeTracker:
    """Follows one cube. A cube is only reported while it is clear of its own-colour bin."""

    def __init__(self, colour, own_bin):
        self.colour, self.bin, self.last, self.lost = colour, own_bin["region"], None, 0

    def step(self, hsv):
        """-> (u, v, area, width, touches_bin) in half-res px, or NaNs if not visible."""
        m = colour_mask(hsv, self.colour)
        outside = cv2.bitwise_and(m, cv2.bitwise_not(self.bin))
        bl, lab = blobs(outside, MIN_CUBE_PX)
        if self.last is not None:
            gate = 70 + 25 * self.lost
            bl = [b for b in bl if np.linalg.norm(b["c"] - self.last) < gate]
        if not bl:
            self.lost += 1
            return (np.nan,) * 4 + (False,)
        b = max(bl, key=lambda q: q["area"]) if self.last is None else \
            max(bl, key=lambda q: q["area"] - 15 * np.linalg.norm(q["c"] - self.last))
        blob = (lab == b["label"]).astype(np.uint8)
        touches = bool((cv2.dilate(blob, K3) & (self.bin > 0)).any())
        self.last, self.lost = b["c"], 0
        hull = cv2.convexHull(cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0])
        mo = cv2.moments(hull)                       # hull centroid is steadier when fingers cover part of the cube
        width = np.percentile(blob.sum(1)[blob.sum(1) > 0], 80)
        return mo["m10"] / mo["m00"], mo["m01"] / mo["m00"], b["area"], float(width), touches


def bin_change(before, after, bins):
    """How much each bin's inside changed between two frames: independent evidence of where a cube landed."""
    d = cv2.absdiff(cv2.GaussianBlur(before, (7, 7), 0), cv2.GaussianBlur(after, (7, 7), 0)).max(2)
    return {c: round(float((d[b["region"] > 0] > 28).mean()), 3) for c, b in bins.items()}


def hand_at(frame, reference, spot):
    """Share of the area around a cube's start spot that turned skin-coloured since the clip began.
    Used when MediaPipe cannot see the whole hand (for example at the far edge of the picture)."""
    u, v = int(spot[0]), int(spot[1])
    box = (slice(max(0, v - 55), v + 10), slice(max(0, u - 45), u + 45))
    a, b = frame[box], reference[box]
    h = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    skin = (h[..., 0] >= 3) & (h[..., 0] <= 22) & (h[..., 1] > 60) & (h[..., 2] > 35) & (h[..., 2] < 215)
    return float((skin & (cv2.absdiff(a, b).max(2) > 35)).mean())


def to_half(img):
    return cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
