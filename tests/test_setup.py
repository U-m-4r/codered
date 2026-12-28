"""Do all files name the same versions, and does the code work from any folder?  Laptop environment:  python tests/test_setup.py"""
import re
import subprocess
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
read = lambda f: (ROOT / f).read_text(encoding="utf8")
V, pod = yaml.safe_load(read("configs/versions.yaml")), read("pod/setup.sh")
for name, want in dict(GROOT_COMMIT=V["gr00t"]["commit"], LAB_TAG=V["isaac_lab"]["tag"], LAB_COMMIT=V["isaac_lab"]["commit"], MODEL_REV=V["gr00t_model"]["revision"]).items():
    got = re.search(rf"^{name}=(\S+)", pod, re.M)[1]
    assert got == want, f"pod/setup.sh has {name}={got}, configs/versions.yaml has {want}"
for env, lines in dict(gr00t=[f"torch=={V['torch']['gr00t']}"], isaac=[f"torch=={V['torch']['isaac']}", f"isaacsim=={V['isaac_sim']}"]).items():
    have = {x.split()[0] for x in read(V["packages"][env]).splitlines() if x.strip()}
    assert set(lines) <= have, f"{V['packages'][env]} lacks {set(lines) - have}"

files = subprocess.run(["git", "-C", str(ROOT), "ls-files", "*.py", "*.ps1", "*.sh", "*.yaml"], capture_output=True, text=True, check=True).stdout.split()
fixed = [f"{f}:{i}: {line.strip()[:90]}" for f in files if f != "tests/test_setup.py" for i, line in enumerate(read(f).splitlines(), 1) if re.search(r"\b[A-Za-z]:[/\\]", line)]
assert not fixed, "paths that exist only on one computer:\n" + "\n".join(fixed)
print(f"setup: versions agree, no fixed drive paths in {len(files)} files")
