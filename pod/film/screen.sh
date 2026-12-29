#!/bin/bash
# A real screen on the pod, seen in a browser through an SSH tunnel (ports open only inside the pod)
Xvfb :1 -screen 0 1920x1080x24 +extension GLX +extension RANDR > /workspace/xvfb.log 2>&1 &
sleep 2; export DISPLAY=:1
openbox > /dev/null 2>&1 &
x11vnc -display :1 -localhost -forever -shared -nopw -quiet -rfbport 5901 > /workspace/x11vnc.log 2>&1 &
sleep 1; exec websockify --web /usr/share/novnc 127.0.0.1:6080 127.0.0.1:5901
