#!/usr/bin/env bash
# Start a detached, delayed live check of the classifier results (needs the result-frame firmware).
#   tools/live_check.sh ACTIVITY DURATION_S [DELAY_S]
# ACTIVITY is what you ACTUALLY do (still, sit, stand, walk, run, or tap ...); it only names the log:
#   data/live_ACTIVITY.log gets the tools/parse_imu.py summary of this run, appended with a time stamp.
# Env: IMU_PORT (default /dev/ttyAMA0)
set -euo pipefail

act=${1:-}; dur=${2:-}; delay=${3:-15}
if [[ -z $act || -z $dur ]]; then
  echo "usage: $0 ACTIVITY DURATION_S [DELAY_S]" >&2; exit 2
fi
[[ $act   =~ ^[A-Za-z0-9_-]+$ ]] || { echo "ACTIVITY: letters, digits, - and _ only" >&2; exit 2; }
[[ $dur   =~ ^[0-9]+$ ]] || { echo "DURATION_S must be a whole number of seconds" >&2; exit 2; }
[[ $delay =~ ^[0-9]+$ ]] || { echo "DELAY_S must be a whole number of seconds" >&2; exit 2; }
command -v tmux >/dev/null || { echo "tmux is not installed" >&2; exit 1; }

port=${IMU_PORT:-/dev/ttyAMA0}
root=$(cd "$(dirname "$0")/.." && pwd)
name="live-$act"
mkdir -p "$root/data"

if tmux has-session -t "$name" 2>/dev/null; then
  echo "tmux session '$name' is already running" >&2; exit 1
fi

tmux new-session -d -s "$name" -c "$root" bash -c '
  echo "live check starts in $1 s ..."; sleep "$1"
  { echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) activity=$3 duration=$4 s"
    python3 tools/parse_imu.py "$2" "$4" 2>&1
    echo "exit code: $?"; } | tee -a "data/live_$3.log"
  sleep 5
' _ "$delay" "$port" "$act" "$dur"

echo "started '$name': waits ${delay}s, listens ${dur}s. Log: data/live_${act}.log"
echo "attach: tmux attach -t $name    (detach: Ctrl-b d)"
