#!/bin/bash
# Wait on the laptop until a milestone on the GPU machine ends, then print a short summary.
#
#   wait.sh HOST [KEY] [--every SECONDS] [--stall-min MINUTES]
#
# KEY is the milestone's marker name (2a, 2b-5000, video-10000, eval-2b-5000-quick, bench, ...);
# without it, the milestone running now. Every --every seconds (default 300) it reads the machine
# over SSH and exits as soon as one of these holds:
#   0  KEY.done appeared                      2  no new log line for --stall-min minutes (default 20)
#   1  KEY.failed appeared                       while the GPU is idle
#   3  the milestone is no longer running and left no marker (or the tmux session is gone)
#   4  the machine did not answer for four polls in a row
# Meant to run in the background: `wait.sh HOST 2a > wait-2a.log 2>&1 &`.
set -uo pipefail
HOST="${OPI_BOX:-}"
[ $# -gt 0 ] && [ "${1#-}" = "$1" ] && { HOST="$1"; shift; }
KEY=""
[ $# -gt 0 ] && [ "${1#-}" = "$1" ] && { KEY="$1"; shift; }
EVERY=300 STALL_MIN=20
while [ $# -gt 0 ]; do
    case "$1" in
        --every) EVERY="$2"; shift ;;
        --stall-min) STALL_MIN="$2"; shift ;;
        *) echo "wait.sh: unknown option $1" >&2; exit 64 ;;
    esac
    shift
done
[ -n "$HOST" ] || { echo "usage: wait.sh HOST [KEY] [--every S] [--stall-min M]" >&2; exit 64; }
[ -z "$KEY" ] || [[ "$KEY" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "wait.sh: bad key $KEY" >&2; exit 64; }

say() { echo "[wait $(date +%H:%M)] $*"; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 "$HOST" "$1" < /dev/null; }

# One SSH call per poll: the markers, the log's size, whether the job and tmux are alive, the GPU.
probe() {
    remote "J=~/opi-job; K=\"$KEY\"; [ -n \"\$K\" ] || K=\$(cat \$J/current 2>/dev/null)
echo \"key=\$K\"
for s in done failed; do [ -n \"\$K\" ] && [ -f \$J/state/\$K.\$s ] && echo \"marker=\$s\"; done
echo \"log=\$(stat -c %s \$J/job.log 2>/dev/null || echo 0)\"
alive=0; [ -f \$J/pid ] && kill -0 \$(cat \$J/pid) 2>/dev/null && alive=1; echo \"alive=\$alive\"
echo \"tmux=\$(tmux has-session -t opi 2>/dev/null && echo 1 || echo 0)\"
echo \"gpu=\$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')\"
echo \"phase=\$(cat \$J/phase 2>/dev/null)\"
echo \"step=\$(grep -a '^step ' \$J/job.log 2>/dev/null | tail -1 | cut -c1-120)\""
}

finish() {   # $1 exit code, $2 why
    say "$2"
    remote "J=~/opi-job; K=\"$KEY\"; [ -f \$J/state/\$K.json ] && { echo '-- summary'; cat \$J/state/\$K.json; }; echo '-- log'; tail -n 8 \$J/job.log" 2>/dev/null
    exit "$1"
}

say "waiting on $HOST ${KEY:+for $KEY }(every ${EVERY}s, stall after ${STALL_MIN} min)"
sleep "$(( EVERY < 60 ? EVERY : 60 ))"    # let a milestone that was just started clear its old marker first
last_log=-1 last_change=$(date +%s) misses=0
while true; do
    if ! out=$(probe); then
        misses=$((misses + 1))
        say "no answer from $HOST ($misses)"
        [ "$misses" -ge 4 ] && { say "the machine did not answer for four polls"; exit 4; }
        sleep "$EVERY"; continue
    fi
    misses=0
    get() { echo "$out" | sed -n "s/^$1=//p" | head -1; }
    [ -z "$KEY" ] && KEY=$(get key)
    marker=$(get marker) log=$(get log) alive=$(get alive) tmux=$(get tmux) gpu=$(get gpu)
    say "${KEY:-?} | $(get phase) | gpu ${gpu:-?}% | $(get step | cut -c1-90)"
    [ "$marker" = "done" ] && finish 0 "$KEY is done"
    [ "$marker" = failed ] && finish 1 "$KEY FAILED"
    if [ "$alive" != 1 ]; then
        # One more look: the marker may have landed just after the probe.
        out=$(probe) && [ -n "$(get marker)" ] && { [ "$(get marker)" = "done" ] && finish 0 "$KEY is done"; finish 1 "$KEY FAILED"; }
        finish 3 "the milestone is not running and left no marker (tmux session: $tmux)"
    fi
    now=$(date +%s)
    if [ "$log" != "$last_log" ]; then last_log="$log"; last_change=$now; fi
    if [ $((now - last_change)) -ge $((STALL_MIN * 60)) ] && [ "${gpu:-0}" -lt 5 ] 2>/dev/null; then
        finish 2 "no new log line for $(( (now - last_change) / 60 )) min and the GPU is idle: stalled?"
    fi
    sleep "$EVERY"
done
