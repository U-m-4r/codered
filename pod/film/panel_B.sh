show() {
  echo "RunPod GPU pod over SSH   $(date -u "+%d %b %Y %H:%M:%S UTC")"; echo
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader | awk -F", " "{print \$1\"\n  load \"\$2\"   memory \"\$3\" of \"\$4\"\n  power \"\$5}"
  echo; echo "Brain B (GR00T N1.6 trained on our videos)"; echo "drives the robot by itself: camera picture and"; echo "joint angles in, movements out."; echo
  echo "Practice scenes, run for this film."; echo "Not one of the 30 test scenes."; echo
  grep "evaluate\]" /workspace/film_B.log 2>/dev/null | tail -2 | cut -c1-64
}
printf "\033[2J"; while true; do x=$(show | cut -c1-66 | sed "s/$/\x1b[K/"); printf "\033[H%s\033[J" "$x"; sleep 1; done
