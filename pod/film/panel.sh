#!/bin/bash
# Live facts only: this pod, its GPU, the running programs and their own logs
cd /workspace/codered
show() {
  echo "RunPod GPU pod over SSH   $(date -u "+%d %b %Y %H:%M:%S UTC")"; echo
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader | awk -F", " "{print \$1\"\n  load \"\$2\"   memory \"\$3\" of \"\$4\"\n  power \"\$5\"   \"\$6\" C\"}"
  echo; echo "Programs on the GPU"; ps -eo etime,args | grep -E "[p]ython.*(sim/|train/|eval/)" | grep -vE "bash|telemetry" | sed -E "s#/workspace/[^ ]*/python(3)?##" | cut -c1-72 | head -6
  echo; echo "Recording demos in Isaac Sim"; for f in outputs/record_*.log /workspace/film.log; do grep -h "^.record" $f 2>/dev/null | tail -1 | cut -c1-72; done
  if [ -f outputs/shifted/run.json ]; then echo; echo "Training GR00T N1.6 (brain B, our videos)"; tr "\r" "\n" < outputs/second_try.log | grep -E "it/s|s/it|.loss." | tail -5 | cut -c1-72; fi
}
printf "\033[2J"
while true; do x=$(show | cut -c1-66 | sed "s/$/\x1b[K/"); printf "\033[H%s\033[J" "$x"; sleep 1; done
