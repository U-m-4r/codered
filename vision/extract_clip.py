"""Video -> plan file (JSON) + debug video.

  python vision/extract_clip.py                 all clips
  python vision/extract_clip.py L03_clip_12     one clip
Add --no-video to skip debug videos, --retrack to redo the slow per-frame detection.
"""
import json
import sys
import cv2
import numpy as np
from calibrate_table import calibrate
from common import all_clips, BGR, BIN_H, BIN_W, COLOURS, CUBE, DEBUG, OUT, RAW, SCALE, TRACKS, clip_info
from detect_cubes_bins import bin_change, hand_at, to_half
from segment_phases import find_picks
from track_clip import save_tracks

# a cube that touches its bin's edge from the side is at most half a bin plus half a (diagonal) cube from the centre
OVER_BIN = BIN_W / 2 + CUBE * 2 ** 0.5 / 2

r2 = lambda a, d=2: [round(float(v), d) for v in a]


def read_half(video):
    cap, out = cv2.VideoCapture(str(video)), []
    while True:
        ok, img = cap.read()
        if not ok:
            return out
        out.append(to_half(img))


def extract(name, video=True, retrack=False):
    info, src = clip_info(name), RAW / f"{name}.mp4"
    if retrack or not (TRACKS / f"{name}.npz").exists():
        save_tracks(src)
    z = np.load(TRACKS / f"{name}.npz")
    cam, frames, fps = calibrate(src), read_half(src), float(z["fps"])
    bins_xy = {c: cam.to_table(z[f"bin_{c}"][0] / SCALE, BIN_H / 2) for c in COLOURS}

    # where did each cube go? see which bin's contents changed between before and after the pick
    regions = {}
    for c in COLOURS:
        m = np.zeros(frames[0].shape[:2], np.uint8)
        cv2.fillConvexPoly(m, z[f"bin_{c}"][1:].astype(np.int32), 255)
        regions[c] = dict(region=m)

    def landed_in(start, next_start):
        change = bin_change(frames[max(0, start - 3)], frames[next_start - 3 if next_start else -3], regions)
        return max(change, key=change.get), change

    picks, starts, grab = find_picks(z, cam, bins_xy, landed_in, lambda i, spot: hand_at(frames[i], frames[0], spot))

    checks = {
        "three_picks": len(picks) == 3,
        "start_positions_found": all(v is not None for v in starts.values()),
        "goal_bins_agree": bool(picks) and all(p["goal"] == p["goal_by_path"] for p in picks),
        "cubes_in_matching_bins": bool(picks) and all(p["goal"] == p["cube"] for p in picks),
        "three_different_bins": len({p["goal"] for p in picks}) == 3,
        "phases_in_order": all(a <= b for p in picks for a, b in p["frames"].values()) and
                           all(picks[i]["frames"]["release"][1] <= picks[i + 1]["frames"]["grasp"][1] for i in range(len(picks) - 1)),
        "paths_end_over_bin": bool(picks) and all(p["end_error"] < OVER_BIN for p in picks),
        # a cube can only look 1.0-1.41x as wide by turning; far outside that, the height estimate is not physical
        "cube_size_plausible": bool(picks) and all(0.85 < k < 1.6 for p in picks for k in p["turn"]),
        "heights_plausible": bool(picks) and all(3 < p["path"][:, 2].max() < 35 for p in picks),
        "timestamps_increase": bool((np.diff(z["stamps"]) > 0).all()),
        "grasp_seen": bool(picks) and all(p["frames"]["grasp"][1] - p["frames"]["grasp"][0] >= 3 for p in picks),
        "finite_values": all(np.isfinite(p["path"]).all() for p in picks),
        "calibration_ok": cam.rms < 5 and len(cam.markers) >= 3,
    }
    plan = {
        **info, "source_video": src.name, "fps": round(fps, 3), "frames": len(frames),
        "table_frame": {"origin": "marker 0 centre", "x": "toward marker 1", "y": "toward marker 3 and the bins",
                        "height": "up from the table", "units": "cm", "handedness": "left (flip one axis for a right-handed simulator)"},
        "camera": {"focal_px": cam.f, "rvec": r2(cam.rvec, 6), "tvec_cm": r2(cam.tvec, 4), "markers_used": cam.markers,
                   "reprojection_px": round(cam.rms, 2), "homography_cm_to_px": [r2(r, 6) for r in cam.homography()]},
        "cube_size_cm": CUBE,
        "initial_cubes": {c: None if starts[c] is None else r2(starts[c]) for c in COLOURS},
        "bins": {c: r2(bins_xy[c]) for c in COLOURS},
        "bin_order_left_to_right": sorted(COLOURS, key=lambda c: bins_xy[c][0]),
        "picks": [{
            "order": i + 1, "cube": p["cube"], "goal_bin": p["goal"],
            "phases_s": {k: r2((a / fps, b / fps), 3) for k, (a, b) in p["frames"].items()},
            "grasp_detected_by": p["grasp_source"], "path_start_s": round(p["s"] / fps, 3),
            "path_xyh_cm": [r2(q) for q in p["path"]],
            "peak_height_cm": round(float(p["path"][:, 2].max()), 1),
            "path_end_to_bin_cm": round(p["end_error"], 1),
            "cube_turn_factor_start_end": r2(p["turn"]), "bin_change": p["change"], "cube_hidden_fraction": round(p["gap"], 2), "hand_seen_fraction": round(p["hand_seen"], 2),
        } for i, p in enumerate(picks)],
        "qa": {"accepted": all(checks.values()), "failed_checks": [k for k, v in checks.items() if not v], "checks": checks},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(plan, indent=1))
    if video:
        write_debug(name, frames, z, cam, plan, picks, grab, bins_xy, fps)
    return plan


def write_debug(name, frames, z, cam, plan, picks, grab, bins_xy, fps):
    """Draw detections, the current phase and a top-down map of the recovered 3D path."""
    DEBUG.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(str(DEBUG / f"{name}_debug.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w + 300, h))
    px = lambda x, y, q=0: tuple(int(round(v)) for v in cam.to_pixel(x, y, q) * SCALE)
    mp = lambda x, y: (int(w + 30 + x * 4), int(60 + y * 4))
    sheet = np.array([px(0, 0), px(60, 0), px(60, 40), px(0, 40)], np.int32)
    txt = lambda im, s, p, col=(255, 255, 255), sc=.5: cv2.putText(im, s, p, 0, sc, col, 1, cv2.LINE_AA)
    for i, f in enumerate(frames):
        im = np.full((h, w + 300, 3), 30, np.uint8)
        im[:, :w] = f
        cv2.polylines(im, [sheet], True, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.rectangle(im, mp(0, 0), mp(60, 40), (230, 230, 230), 1)
        for c in COLOURS:
            cv2.polylines(im, [z[f"bin_{c}"][1:].astype(np.int32)], True, BGR[c], 2, cv2.LINE_AA)
            x, y = bins_xy[c]
            cv2.rectangle(im, mp(x - 5.25, y - 5.25), mp(x + 5.25, y + 5.25), BGR[c], 2)
            q = plan["initial_cubes"][c]
            if q:
                cv2.rectangle(im, mp(q[0] - 2.75, q[1] - 2.75), mp(q[0] + 2.75, q[1] + 2.75), BGR[c], -1)
            u, v, _, cw, _ = z[f"cube_{c}"][i]
            done = any(p["cube"] == c and i > p["e"] for p in picks)
            if np.isfinite(u) and not done:
                r = int(cw / 2 + 4)
                cv2.rectangle(im, (int(u) - r, int(v) - r), (int(u) + r, int(v) + r), BGR[c], 2)
        if np.isfinite(z["hand"][i]).all():
            for u, v in z["hand"][i]:
                cv2.circle(im, (int(u), int(v)), 5, (0, 255, 255), -1)
        if np.isfinite(grab[i]).all():
            cv2.circle(im, (int(grab[i][0]), int(grab[i][1])), 7, (255, 0, 255), 2)
        label, height = "idle", None
        for k, p in enumerate(picks):
            for ph, (a, b) in p["frames"].items():
                if a <= i < b:
                    label = f"pick {k + 1}: {p['cube']} - {ph.upper()}"
            m = min(i, p["e"]) - p["s"]
            if m > 0:
                pts = np.array([mp(*q[:2]) for q in p["path"][:m + 1]], np.int32)
                cv2.polylines(im, [pts], False, BGR[p["cube"]], 2, cv2.LINE_AA)
                if i <= p["e"]:
                    height = p["path"][m, 2]
        cv2.rectangle(im, (0, h - 34), (w, h), (0, 0, 0), -1)
        txt(im, f"{name}   {i / fps:5.2f}s   {label}", (10, h - 11), sc=.65)
        txt(im, "table seen from above", (w + 30, 35))
        txt(im, f"height: {height:.0f} cm" if height is not None else "height: -", (w + 30, 360), sc=.6)
        for k, p in enumerate(picks):
            if i >= p["e"]:
                txt(im, f"{k + 1}. {p['cube']} cube -> {p['goal']} bin", (w + 30, 395 + 25 * k), BGR[p["cube"]])
        out.write(im)
    out.release()


if __name__ == "__main__":
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or all_clips()
    for n in names:
        try:
            p = extract(n, "--no-video" not in flags, "--retrack" in flags)
            print(n, p["split"], "OK" if p["qa"]["accepted"] else f"REJECTED {p['qa']['failed_checks']}",
                  " ".join(f"{q['cube']}->{q['goal_bin']}" for q in p["picks"]), flush=True)
        except Exception as e:
            print(n, "ERROR", type(e).__name__, e, flush=True)
