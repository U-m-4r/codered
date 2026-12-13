"""Stands in for GR00T and answers with the scripted, known-good movements. If the test script is right, this must score almost 30/30.
Cheats on purpose (it knows the scene from the seed), so it is never a result.  Laptop environment; needs eval/make_layouts.py first."""
import io
import json
import sys
from multiprocessing.connection import Listener
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from layout import GR1_FPS, Trajectory, to_gr1

port = int(sys.argv[1]) if len(sys.argv) > 1 else 5556
tr = {int(f.stem[-2:]): Trajectory(json.loads(f.read_text())) for f in (ROOT / "tests/out/eval_plans").glob("test_*.json")}
with Listener(("127.0.0.1", port), authkey=b"codered-local") as server:
    print("ready", flush=True)
    with server.accept() as c:
        while True:
            try:
                q = np.load(io.BytesIO(c.recv_bytes()), allow_pickle=False)
            except EOFError:
                break
            first, f = divmod(int(q["seed"]), 10000)
            act = [[to_gr1(tr[min(first + i, 30)]((f + k + 1) / GR1_FPS)) for k in range(16)] for i in range(len(q["joints"]))]
            b = io.BytesIO()
            np.savez(b, action=np.array(act, np.float32))
            c.send_bytes(b.getvalue())
