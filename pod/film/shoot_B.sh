export DISPLAY=:1; until wmctrl -l | grep -q "Isaac Lab" || ! tmux has-session -t filmB; do sleep 2; done; sleep 5
wmctrl -r "Isaac Lab" -b remove,maximized_vert,maximized_horz; wmctrl -r "Isaac Lab" -e 0,0,0,1380,1050
until grep -q "free to fall" /workspace/film_B.log || ! tmux has-session -t filmB; do sleep 2; done; bash /workspace/shoot.sh 3_brain_B_live filmB
