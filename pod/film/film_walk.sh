#!/bin/bash
# The robot walks to the table and acts out one plan from our videos, live in the plain Isaac Sim window, and the pod screen is filmed.
# A replay in physics, not the trained brain.  film_walk.sh L01_clip_01   (in tmux session filmW)
set -uo pipefail
R=/workspace/codered; P=/workspace/film_walk; export DISPLAY=:1; rm -rf $P; mkdir -p $P/data $P/tests/out; cp -r $R/{sim,configs,retarget} $P/; ln -s $R/data/waypoints $P/data/waypoints
python3 - <<"E2"
f="/workspace/film_walk/sim/replay.py"; s=open(f).read()
def r(a,b):
    global s; assert s.count(a)==1,a; s=s.replace(a,b)
r("sim.set_camera_view([1.5, 0.9, 1.8], [0.35, 0.0, 1.0])","sim.set_camera_view([2.7, 1.9, 1.9], [-0.25, 0.0, 0.75])")
r("ws.walk_in(q0)","print('[film] walking', time.time(), flush=True); ws.walk_in(q0, each=lambda: None)")
r("ws.start(tr)","ws.start(tr); print('[film] sorting', time.time(), flush=True)")
r("ws.play(render=bool(a.visualizer))","ws.play(render=round(t / ws.dt) % 8 == 7)")
r("        fell = ws.pose()","        print('[film] end', time.time(), 'sim seconds of sorting', round(t, 1), flush=True)\n        fell = ws.pose()")
open(f,"w").write(s)
E2
cat > $P/panel.sh <<"E3"
show() {
  echo "RunPod GPU pod over SSH   $(date -u "+%d %b %Y %H:%M:%S UTC")"; echo
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader | awk -F", " "{print \$1\"\n  load \"\$2\"   memory \"\$3\" of \"\$4\"\n  power \"\$5}"
  echo; echo "The robot walks to the table, then acts out"; echo "the moves planned from our human video $1"; echo; echo "Replay in physics, not the trained brain."; echo "Walking: NVIDIA's Agile policy."; echo
  grep -aE "\[(walk|replay)\]" /workspace/film_walk.log 2>/dev/null | tail -3 | cut -c1-64
}
printf "\033[2J"; while true; do x=$(show $1 | cut -c1-66 | sed "s/$/\x1b[K/"); printf "\033[H%s\033[J" "$x"; sleep 1; done
E3
pkill -x xterm; nohup xterm -geometry 68x66+1384+0 -fa "DejaVu Sans Mono" -fs 9 -bg "#101418" -fg "#d8e0e8" -T "pod terminal" -e bash $P/panel.sh ${1%%_*} > /dev/null 2>&1 &
( until wmctrl -l | grep -q "Isaac Lab"; do sleep 1; done; sleep 4; wmctrl -r "Isaac Lab" -b remove,maximized_vert,maximized_horz; wmctrl -r "Isaac Lab" -e 0,0,0,1380,1050
  until grep -q "film\] walking" /workspace/film_walk.log; do sleep 0.5; done; date +"film starts %s.%N" >> /workspace/film_walk_times.log; bash /workspace/shoot.sh 4_walk_and_sort filmW ) &
S=$!; sed "s#cd /workspace/codered;#cd $P;#" /workspace/window.sh > $P/window.sh
bash $P/window.sh replay.py --kind human --ids $1 --max_envs 1 > /workspace/film_walk.log 2>&1; sleep 1
