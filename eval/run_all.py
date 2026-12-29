"""Test every brain unattended: starts GR00T with one brain, lets the simulator score it, stops it, next brain.  Any Python.

  python eval/run_all.py                       A and B on the 30 test scenes (C: --brains control), then on the same 30 with changed looks
  python eval/run_all.py --brains human --scenes tuning
Results -> outputs/eval/<brain>/<scenes>/. Run again after an interruption: finished scenes are kept. Then: python eval/report.py
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIN = sys.platform == "win32"
NEAR = ROOT.parent                                          # GR00T and Isaac Sim are expected next to this repo, on the laptop and on the pod
GROOT_HOME = Path(os.environ.get("GR00T_HOME", NEAR / "gr00t16" if WIN else NEAR))
GROOT_PY = os.environ.get("GR00T_PYTHON", str(GROOT_HOME / ("env_gr00t/Scripts/python.exe" if WIN else "env_gr00t/bin/python")))
ISAAC_PY = os.environ.get("ISAAC_PYTHON", str(NEAR / "env_isaacsim/bin/python"))      # Windows uses sim/run.ps1 and ISAAC_HOME instead


def setting(name):
    return re.search(rf"^  {name}: *(\S+)", (ROOT / "configs/eval.yaml").read_text(encoding="utf8"), re.M)[1]


def wait_ready(server, log, limit=900):
    t = time.time()
    while time.time() - t < limit:
        if "[serve] ready" in log.read_text(encoding="utf8", errors="replace"):
            return
        if server.poll() is not None:
            break
        time.sleep(2)
    sys.exit(f"STOP: GR00T did not start, see {log}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--brains", nargs="+", default=["base", "human"])
    p.add_argument("--scenes", nargs="+", default=["test", "changed"], choices=["test", "changed", "tuning"])
    p.add_argument("--out", type=Path, default=ROOT / "outputs/eval")
    p.add_argument("--model", help="use this checkpoint instead of the one in configs/eval.yaml (trial runs)")
    p.add_argument("--port", type=int, default=5555)
    a, extra = p.parse_known_args()                          # the rest goes to sim/evaluate.py
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "OMNI_KIT_ACCEPT_EULA": "YES"}
    if WIN:
        env.setdefault("HF_HOME", str(GROOT_HOME / "cache/huggingface"))
    sim_env = dict(env)
    if not WIN:                                              # what activating the environment would do, plus NVIDIA's fix for crashes at start-up
        venv = Path(ISAAC_PY).parent.parent
        sim_env.update(VIRTUAL_ENV=str(venv), PATH=f"{venv}/bin:{env['PATH']}", OMNI_KIT_ALLOW_ROOT="1")
        if shim := next(venv.glob("lib/python*/site-packages/isaacsim/**/libcarb.env.shim.so"), None):
            sim_env["LD_PRELOAD"] = str(shim)
    if not Path(GROOT_PY).exists():
        sys.exit(f"STOP: GR00T's Python is not at {GROOT_PY}. Set GR00T_HOME (its folder) or GR00T_PYTHON.")
    bad = []
    for brain in a.brains:
        model = a.model or (None if setting(brain) == "null" else str(ROOT / setting(brain)))
        if model and not Path(model).exists():
            sys.exit(f"STOP: {brain} has not been trained yet, {model} is missing")
        for scenes in a.scenes:
            out = (a.out / brain / scenes).resolve()
            if (out / "finished").exists():
                print(f"{brain}/{scenes}: already done")
                continue
            out.mkdir(parents=True, exist_ok=True)
            used = dict(model=model or "base", eval_config=(ROOT / "configs/eval.yaml").read_text(encoding="utf8"), extra=extra)
            rec = out / "setup.json"
            if rec.exists() and json.loads(rec.read_text()) != used:
                sys.exit(f"STOP: {out} was started with other settings. Use another --out folder.")
            rec.write_text(json.dumps(used, indent=1))
            log = out / "server.log"
            with open(log, "w", encoding="utf8") as f:
                server = subprocess.Popen([GROOT_PY, "-u", str(ROOT / "eval/serve.py"), "--port", str(a.port), *(["--model", model] if model else [])], stdout=f, stderr=subprocess.STDOUT, env=env)
                try:
                    wait_ready(server, log)
                    print(f"{brain}/{scenes}: GR00T is ready, starting the simulator", flush=True)
                    args = ["--brain", brain, "--scenes", scenes, "--port", str(a.port), "--out", str(out), *extra]
                    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "sim/run.ps1"), "evaluate.py", *args] if WIN else [ISAAC_PY, str(ROOT / "sim/evaluate.py"), *args]
                    with open(out / "simulator.log", "w", encoding="utf8") as s:
                        sim = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=sim_env, text=True, encoding="utf8", errors="replace")
                        for line in sim.stdout:
                            s.write(line)
                            if line.startswith("[evaluate]") or "Traceback" in line or "Error" in line[:60]:
                                print(line, end="", flush=True)
                        sim.wait()
                finally:
                    try:
                        server.wait(20)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait()
            if not (out / "finished").exists():
                bad.append(f"{brain}/{scenes}")
                print(f"{brain}/{scenes}: NOT finished, see {out / 'simulator.log'}")
    sys.exit(f"Run again to continue: {bad}" if bad else 0)


if __name__ == "__main__":
    main()
