# films the pod screen, untouched, until the named tmux session ends:  shoot.sh NAME SESSION
export DISPLAY=:1; xdotool mousemove 1375 1070
ffmpeg -loglevel error -y -f x11grab -draw_mouse 0 -framerate 6 -video_size 1920x1080 -i :1 -c:v libx264 -preset veryfast -crf 18 -threads 2 -pix_fmt yuv420p /workspace/footage/$1.mkv &
F=$!; while tmux has-session -t $2 2>/dev/null; do sleep 2; done; sleep 2; kill -INT $F; wait $F
