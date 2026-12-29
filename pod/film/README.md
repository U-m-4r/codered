# Watching and filming Isaac Sim on the pod

The pod has no monitor. `screen.sh` starts a virtual one that a browser on the laptop can show through an SSH tunnel. Nothing is open to the internet.

1. On the pod, once: `apt-get install -y xvfb x11vnc novnc websockify openbox xterm wmctrl xdotool ffmpeg`, and copy these scripts to `/workspace`.
2. On the pod, in tmux: `bash /workspace/screen.sh`
3. On the laptop: `ssh -i KEY -p PORT -N -L 127.0.0.1:6080:127.0.0.1:6080 root@POD`, then open `http://127.0.0.1:6080/vnc.html`

| Script | What it does |
|---|---|
| `window.sh` | Runs a simulator script with its real window, e.g. `window.sh record.py --kind shifted --max_envs 12 --out /workspace/film` |
| `film_B.sh` | Trained brain B sorting by itself on practice scenes, for the camera only; never counted as a result |
| `shoot.sh`, `shoot_B.sh` | Record the pod's screen, untouched |
| `panel.sh`, `panel_B.sh` | The terminal beside it: live GPU numbers and the programs' own logs |
| `try.sh`, `seen.sh` | Practice runs: other steps per plan; layouts B was trained on |
