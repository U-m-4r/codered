"""Which video did each training demo come from?  Laptop environment.

  python dataset/provenance.py            -> data/provenance.csv, one row per filmed clip (add "human control" to follow the random plans too)
Follows every clip: video -> plan -> robot waypoints -> physics check -> recording in the simulator -> training demo, with a fingerprint of each file.
The last link is proven by content: the numbers and the video in the training set must be the ones in the recording. Stops if a link is broken.
"""
import csv
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"
VIDEO = "videos/chunk-000/observation.images.ego_view"
SOURCES = dict(human=("extracted", "rejected"), control=("control_plans",))
KINDS = sys.argv[1:] or ["human"]
FIELDS = ["id", "source", "layout", "split", "status", "reason", "raw_video", "raw_video_sha256", "plan", "plan_sha256", "retarget_config", "waypoints", "waypoints_sha256",
          "physics_check", "recording_video_sha256", "recording_data_sha256", "dataset", "demo", "demo_frames"]


def fingerprint(f):
    """First 16 characters of the SHA-256. Text files are read with Unix line ends, so Windows and Linux copies agree."""
    if not f.exists():
        return ""
    if f.suffix == ".json":
        return hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]
    h = hashlib.sha256()
    with open(f, "rb") as s:
        while b := s.read(1 << 22):
            h.update(b)
    return h.hexdigest()[:16]


def by_id(f):
    return {r["id"]: r for r in json.loads(f.read_text())} if f.exists() else {}


def same_demo(kind, id_, i):
    """Is demo i of the training set really this recording?"""
    z, t = np.load(D / f"sim_episodes/{kind}/{id_}.npz"), pd.read_parquet(D / f"lerobot/{kind}/data/chunk-000/episode_{i:06d}.parquet")
    numbers = all(np.array_equal(np.stack(t[c]), z[k].astype(np.float64)) for c, k in (("observation.state", "state"), ("action", "action")))
    return numbers and fingerprint(D / f"sim_episodes/{kind}/{id_}.mp4") == fingerprint(D / f"lerobot/{kind}/{VIDEO}/episode_{i:06d}.mp4")


def row(job):
    kind, id_, why, physics, recorded, demos = job
    human = kind == "human"
    plan = next((f for f in ((D / f"extracted/{id_}.json", D / f"rejected/{id_}.json") if human else (D / f"control_plans/{id_}.json",)) if f.exists()), None)
    p = json.loads(plan.read_text())
    raw = next((f for f in (D / f"raw_videos/{id_}.mp4", D / f"rejected/{id_}.mp4") if f.exists()), None) if human else None
    way = D / f"waypoints/{'test_layouts' if p['split'] == 'test' else kind}/{id_}.json"
    w = json.loads(way.read_text()) if way.exists() else None
    r = dict(id=id_, source="our video" if human else "random plan", layout=p["layout_id"], split=p["split"], plan=plan.relative_to(ROOT).as_posix(), plan_sha256=fingerprint(plan))
    if human:
        r.update(raw_video=raw.name if raw else "", raw_video_sha256=fingerprint(raw) if raw else "")
    if w:
        r.update(retarget_config=w["retarget_config"], waypoints=way.relative_to(ROOT).as_posix(), waypoints_sha256=fingerprint(way))
    if id_ in physics:
        r["physics_check"] = "passed" if physics[id_]["success"] else "failed"
    if recorded.get(id_, {}).get("success"):
        r.update(recording_video_sha256=fingerprint(D / f"sim_episodes/{kind}/{id_}.mp4"), recording_data_sha256=fingerprint(D / f"sim_episodes/{kind}/{id_}.npz"))
    problems = []
    if human and not raw:
        problems.append("video missing")
    if w and w["source_plan"] != plan.name:
        problems.append(f"waypoints were made from {w['source_plan']}")
    if id_ in recorded and w and recorded[id_]["retarget_config"] != w["retarget_config"]:
        problems.append("recorded with other retarget settings")
    if id_ in demos:
        e = demos[id_]
        r.update(dataset=f"data/lerobot/{kind}", demo=e["episode_index"], demo_frames=e["length"])
        if p["split"] == "test" or why or not (w and w["qa"]["accepted"]) or not recorded.get(id_, {}).get("success"):
            problems.append("used for training although it was not accepted")
        elif not same_demo(kind, id_, e["episode_index"]):
            problems.append("the training demo is not this recording")
    if why:
        r.update(status="rejected: video", reason=why)
    elif p["split"] == "test":
        r.update(status="test layout, never trained on")
    elif not w or not w["qa"]["accepted"]:
        r.update(status="rejected: robot cannot do it", reason="; ".join(w["qa"]["problems"][:3]) if w else "no waypoints")
    elif id_ in demos:
        r.update(status="used for training")
    elif id_ in recorded and not recorded[id_]["success"]:
        r.update(status="rejected: failed in the simulator", reason="not in its bin: " + ", ".join(c for c, ok in recorded[id_]["cubes"].items() if not ok))
    elif id_ in recorded:
        r.update(status="spare", reason="recorded, left out so that both sets have the same size")
    else:
        r.update(status="spare", reason="not recorded, enough demos")
    return r, [f"{id_}: {x}" for x in problems]


def dataset_fingerprint(kind):
    """Same sum as train/train.py writes to run.json."""
    p = D / "lerobot" / kind
    h = hashlib.sha256()
    for f in sorted(f for f in p.rglob("*") if f.is_file() and f.name not in ("stats.json", "relative_stats.json")):
        h.update(f.relative_to(p).as_posix().encode() + f.read_bytes())
    return h.hexdigest()


def main():
    with open(D / "extracted/rejections.csv", encoding="utf8", newline="") as f:
        why = {r["clip_id"]: r["reason"] or r["failed_checks"] for r in csv.DictReader(f)}
    jobs = []
    for kind, where in ((k, SOURCES[k]) for k in KINDS):
        demos = {e["source_id"]: e for e in map(json.loads, (D / f"lerobot/{kind}/meta/episodes.jsonl").read_text().splitlines())}
        known = sorted({f.stem for w in where for f in (D / w).glob("L*_clip_*.json" if kind == "human" else "rand_*.json")})
        if lost := set(demos) - set(known):
            sys.exit(f"STOP: training demos without a source: {sorted(lost)}")
        a, b = by_id(D / f"waypoints/sim_check_{kind}.json"), by_id(D / f"sim_episodes/{kind}/results.json")
        jobs += [(kind, i, why.get(i, ""), a, b, demos) for i in known]
    with ThreadPoolExecutor(8) as pool:
        out = list(pool.map(row, jobs))
    if problems := [x for _, p in out for x in p]:
        sys.exit("STOP: broken links\n" + "\n".join(problems))
    with open(D / "provenance.csv", "w", encoding="utf8", newline="") as f:
        t = csv.DictWriter(f, FIELDS, lineterminator="\n")
        t.writeheader()
        t.writerows(r for r, _ in out)
    d = pd.DataFrame([r for r, _ in out])
    print(d.groupby(["source", "status"]).size().to_string())
    for kind in KINDS:
        run = ROOT / f"outputs/{kind}/run.json"
        if run.exists():
            same = json.loads(run.read_text())["data"]["sha256"] == dataset_fingerprint(kind)
            print(f"{kind}: this dataset is {'exactly the one' if same else 'NOT the one'} the trained brain in outputs/{kind} saw")


if __name__ == "__main__":
    main()
