"""Run all per-frame detection on one clip and cache the raw tracks (slow part, done once)."""
import sys
from pathlib import Path
import cv2
import numpy as np
from calibrate_table import calibrate
from common import all_clips, COLOURS, RAW, TRACKS
from detect_cubes_bins import CubeTracker, find_bins, to_half
from track_hands import HandTracker


def track(video):
    cap = cv2.VideoCapture(str(video))
    fps, frames, stamps = cap.get(cv2.CAP_PROP_FPS), [], []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        stamps.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        frames.append(to_half(img))
    hsv = [cv2.cvtColor(f, cv2.COLOR_BGR2HSV) for f in frames]
    bins = find_bins(hsv[:9])
    cubes = {c: CubeTracker(c, bins[c]) for c in COLOURS}
    cube = {c: np.array([cubes[c].step(h) for h in hsv], float) for c in COLOURS}
    ht = HandTracker(calibrate(video))
    hand = np.array([ht.step(f, i * 1000 / fps) for i, f in enumerate(frames)])
    ht.close()
    return frames, bins, cube, hand, fps, np.array(stamps)


def save_tracks(video):
    frames, bins, cube, hand, fps, stamps = track(video)
    TRACKS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(TRACKS / f"{Path(video).stem}.npz", hand=hand, fps=fps, stamps=stamps, n=len(frames),
                        **{f"cube_{c}": cube[c] for c in COLOURS},
                        **{f"bin_{c}": np.vstack([bins[c]["centre_px"], bins[c]["hull"]]) for c in COLOURS})


if __name__ == "__main__":
    for v in (sys.argv[1:] or all_clips()):
        save_tracks(RAW / f"{Path(v).stem}.mp4")
        print(v, flush=True)
