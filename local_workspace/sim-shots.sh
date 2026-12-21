#!/usr/bin/env bash
# Capture the simulator window of one run, and nothing else.
# usage: bash sim-shots.sh <shots_dir> <root_pid> [interval_s=4] [title_pattern="Isaac Sim"]
#   root_pid = PID of the process (or subshell) that launched this run's simulator; the script stops when it exits.
# A window is captured only if all of these hold:
#   1. its title contains title_pattern (first filter only; titles of other programs can contain the same text,
#      as the browser window captured in P3-C showed),
#   2. it has _NET_WM_PID and that PID is root_pid or one of its descendants (walk of /proc/<pid>/status PPid),
#   3. its WM_CLASS is not a known browser / terminal class (extra guard).
# Every decision is appended to <shots_dir>/.capture.log (time, window id, pid, class, decision). Window titles are
# not logged, since another program's title can contain private text. Images: JPEG, 1280 px wide, via xwd2png.py.
# Replaces the title-only shoot() of run-p1-ckpt.sh / run-p1b.sh / run-p3c.sh (kept unchanged as run records).
set -u
d=${1:?shots dir}; ROOT=${2:?root pid}; IV=${3:-4}; PAT=${4:-Isaac Sim}
WS="$HOME/桌面/phyai_team"
PY="$WS/physical-ai26-course-project/.venv/bin/python"
mkdir -p "$d"
log="$d/.capture.log"
echo "$(date '+%F %T') start root=$ROOT interval=${IV}s pattern=\"$PAT\" display=${DISPLAY:-}" >> "$log"

is_desc() {  # $1 = pid; true if it is ROOT or a descendant of ROOT
  local p=$1
  while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null; do
    [ "$p" = "$ROOT" ] && return 0
    p=$(awk '/^PPid:/{print $2}' "/proc/$p/status" 2>/dev/null)
  done
  return 1
}

n=0; declare -A seen=()
while kill -0 "$ROOT" 2>/dev/null; do
  win=""
  for id in $(xwininfo -root -tree 2>/dev/null | grep -F "\"$PAT" | grep -v mutter | awk '{print $1}'); do
    pid=$(xprop -id "$id" _NET_WM_PID 2>/dev/null | awk -F' = ' '/_NET_WM_PID/{print $2}')
    cls=$(xprop -id "$id" WM_CLASS 2>/dev/null | awk -F' = ' '/WM_CLASS/{print $2}')
    if [ -z "$pid" ]; then why="reject: no _NET_WM_PID"
    elif ! is_desc "$pid"; then why="reject: pid not in run tree"
    elif echo "$cls" | grep -qiE 'chrome|chromium|firefox|brave|edge|terminal|code'; then why="reject: class"
    else why="accept"; win=$id
    fi
    key="$id|$why"
    if [ -z "${seen[$key]:-}" ]; then   # log each window/decision pair once
      seen[$key]=1
      echo "$(date '+%F %T') window=$id pid=${pid:-none} class=${cls:-none} $why" >> "$log"
    fi
    [ -n "$win" ] && break
  done
  if [ -n "$win" ] && xwd -id "$win" -silent > "$d/.tmp.xwd" 2>/dev/null; then
    "$PY" -I "$WS/xwd2png.py" "$d/.tmp.xwd" "$d/$(date +%H%M%S)_$(printf %03d $n).jpg" 1280 2>/dev/null && n=$((n+1))
  fi
  sleep "$IV"
done
rm -f "$d/.tmp.xwd"
echo "$(date '+%F %T') stop shots=$n" >> "$log"
