"""Turn raw tracks into picks: which cube, when each phase happens, and the 3D path the cube followed.

Lift height: one camera cannot see height directly, but a cube of known size looks bigger as it comes closer, so its
width gives distance, hence height. A turned cube also looks wider (up to 1.41x at 45 degrees), so that is corrected:
  * start: the cube sits on the table at a known distance, so its extra width there is its starting turn;
  * end:   the cube is over the bin it was dropped in, which fixes the extra width there;
  * between the two the correction changes evenly.
The resulting heights are approximate (a few cm).
"""
import numpy as np
from scipy.signal import savgol_filter
from common import COLOURS, CUBE, SCALE

SKIN_SHARE = 0.15   # share of the area around the cube covered by the hand
MOVED_PX = 4        # half-res px: the cube has left its start spot
SAME_SIZE = 0.12     # a cube on its start spot looks as wide as at the start; a lifted one passing in front of it looks wider
NEAR_PX = 50        # half-res px: hand is at the cube


def fill(a, limit):
    """Linear interpolation over gaps no longer than `limit` frames."""
    a = a.copy()
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return a
    i = np.arange(len(a))
    full = np.interp(i, i[ok], a[ok])
    edge = np.diff(np.r_[0, (~ok).astype(int), 0])
    for s, e in zip(np.where(edge == 1)[0], np.where(edge == -1)[0]):
        if e - s <= limit and s > 0 and e < len(a):
            a[s:e] = full[s:e]
    return a


def smooth(a, win=9):
    win = min(win, len(a) - (1 - len(a) % 2))
    return savgol_filter(a, win, 2, axis=0) if win >= 5 else a


def cube_path(t, cam, start_xy, s, e, bin_xy):
    """3D (x, y, height) of the carried cube for frames s..e -> path, hidden fraction, (turn at start, turn at end)."""
    R, C = cam.R, cam.centre
    uvw = np.column_stack([fill(t[s:e + 1, k], 12) for k in (0, 1, 3)])
    ok = np.isfinite(uvw).all(1)
    if ok.sum() < 4:
        return None, 1.0, (np.nan, np.nan)
    i = np.arange(len(uvw))
    uvw = smooth(np.column_stack([np.interp(i, i[ok], uvw[ok, k]) for k in range(3)]))
    size = CUBE * cam.f * SCALE                                   # width in half-res px = turn * size / depth
    depth0 = (R @ np.array([*start_xy, -CUBE / 2]) + cam.tvec)[2]
    turn0 = uvw[0, 2] * depth0 / size
    rays = [np.linalg.inv(cam.K) @ np.array([u / SCALE, v / SCALE, 1]) for u, v, _ in uvw]
    # depth along the last ray that brings the cube closest to its bin (seen from above)
    g = R.T @ rays[-1]
    depth1 = float(np.dot(np.array(bin_xy) - C[:2], g[:2]) / np.dot(g[:2], g[:2]))
    turn1 = uvw[-1, 2] * depth1 / size
    turn = np.linspace(turn0, turn1, len(uvw))
    P = []
    for (u, v, w), ray, k in zip(uvw, rays, turn):
        p = R.T @ (ray * k * size / w) + C
        if -p[2] < CUBE / 2:                                      # never below the table
            p = np.array([*cam.to_table((u / SCALE, v / SCALE), CUBE / 2), -CUBE / 2])
        P.append([p[0], p[1], -p[2] - CUBE / 2])                  # height of the cube's underside
    return smooth(np.array(P)), float(1 - np.isfinite(t[s:e + 1, 0]).mean()), (float(turn0), float(turn1))


def find_picks(z, cam, bins_xy, landed_in, hand_share):
    """landed_in(start_frame, next_start_frame) -> (bin colour, scores): where the images show the cube ended up.
    hand_share(frame, spot) -> how much of the area around a cube is covered by a hand."""
    n, fps = int(z["n"]), float(z["fps"])
    hand = np.stack([[fill(z["hand"][:, j, k], 10) for k in (0, 1)] for j in range(3)]).transpose(2, 0, 1)
    grab = (hand[:, 1] + hand[:, 2]) / 2
    picks, starts = [], {}
    for c in COLOURS:
        t = z[f"cube_{c}"]
        head = t[:15][np.isfinite(t[:15, 0])]
        if len(head) < 5:
            starts[c] = None
            continue
        p0 = np.median(head[:, :2], 0)
        starts[c] = cam.to_table(p0 / SCALE, CUBE / 2)
        d = np.linalg.norm(t[:, :2] - p0, axis=1)
        at_rest = (d <= MOVED_PX) & (np.abs(t[:, 3] / np.median(head[:, 3]) - 1) < SAME_SIZE)
        hit = np.where((t[:, 4] > 0) & (d > 20))[0]
        if not len(hit):
            continue
        e = int(hit[0])
        s = e
        while s > 0 and not at_rest[s]:
            s -= 1
        picks.append(dict(cube=c, s=s, e=e, p0=p0))
    picks.sort(key=lambda p: p["s"])
    for k, p in enumerate(picks):
        t = z[f"cube_{p['cube']}"]
        p["goal"], p["change"] = landed_in(p["s"], picks[k + 1]["s"] if k + 1 < len(picks) else None)
        # second opinion that does not use the bin's appearance: nearest bin, in the image, to where the cube was last seen
        last = t[:p["e"] + 1][np.isfinite(t[:p["e"] + 1, 0])][-1, :2]
        p["goal_by_path"] = min(bins_xy, key=lambda q: np.linalg.norm(z[f"bin_{q}"][0] - last))
        p["path"], p["gap"], p["turn"] = cube_path(t, cam, starts[p["cube"]], p["s"], p["e"], bins_xy[p["goal"]])
    picks = [p for p in picks if p["path"] is not None]

    prev = None
    for k, p in enumerate(picks):
        s, e = p["s"], p["e"]
        nxt = picks[k + 1]["s"] if k + 1 < len(picks) else n - 1
        lo = prev if prev is not None else 0
        # hand reaches the cube: walk back from lift-off while the grab point stays next to it
        dist = np.linalg.norm(grab - p["p0"], axis=1)
        g = s
        while g > lo and dist[g - 1] <= NEAR_PX:        # an unseen hand (NaN) stops the walk
            g -= 1
        source = "hand landmarks"
        if s - g < 3:                                              # hand not seen properly: look at the pixels instead
            g, source = s, "skin colour near the cube"
            while g > lo and hand_share(g - 1, p["p0"]) >= SKIN_SHARE:
                g -= 1
        g = max(g, lo, s - int(1.5 * fps))
        seen = np.where(np.isfinite(grab[lo:g + 1, 0]))[0]
        a = lo if prev is not None else (lo + int(seen[0]) if len(seen) else max(lo, g - int(0.3 * fps)))
        # lifted: first time the cube reaches 70% of its peak height
        h = p["path"][:, 2]
        up = s + int(np.argmax(h >= 0.7 * h.max()))
        up = int(np.clip(up, min(s + 2, e - 1), e - 1))
        # release: the hand goes lowest into the bin, then pulls back
        v = hand[e:nxt, 0, 1]
        if np.isfinite(v).sum() > 3:
            low = int(np.nanargmax(v[:int(1.5 * fps)])) if np.isfinite(v[:int(1.5 * fps)]).any() else 0
            away = np.where(v[low:] < v[low] - 25)[0]
            r = e + low + (int(away[0]) if len(away) else 8)
        else:
            r = e + 15
        r = min(r, nxt - 1 if nxt > e + 1 else e + 1)
        p.update(frames=dict(approach=(a, g), grasp=(g, s), lift=(s, up), transfer=(up, e), release=(e, r)), grasp_source=source,
                 end_error=float(np.linalg.norm(p["path"][-1, :2] - bins_xy[p["goal"]])),
                 hand_seen=float(np.isfinite(z["hand"][a:r + 1, 0, 0]).mean()))
        prev = r
    return picks, starts, grab
