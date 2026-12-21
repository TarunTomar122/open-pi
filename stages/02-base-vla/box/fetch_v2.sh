#!/bin/bash
# The hook for the v2 data downloads. run.sh starts this once per milestone, in the background, at
# the lowest CPU and disk priority, and never waits for it; its output goes to ~/opi-job/fetch_v2.log.
# It does nothing until we turn it on (after we have seen v1 train well), with
#   touch ~/opi-job/state/fetch_v2.on
# Then it fetches, packs and cleans the v2 robot data one source at a time
# (stages/06-v2-data/fetch_v2.sh: nice 19, ionice idle, 3 packing processes, 400 GB always kept free
# for v1). Safe to run again and to be killed at any point: the fetch resumes.
set -uo pipefail
ON="${OPI_JOB_DIR:-$HOME/opi-job}/state/fetch_v2.on"
if [ ! -f "$ON" ]; then
    echo "== $(date -u +%FT%TZ) fetch_v2: off (touch $ON to start)"
    exit 0
fi
cd "$(dirname "$0")/../../.." || exit 1
echo "== $(date -u +%FT%TZ) fetch_v2: starting"
exec nice -n 19 ionice -c 3 bash stages/06-v2-data/fetch_v2.sh --pack --delete-videos ${FETCH_V2_ARGS:-}
