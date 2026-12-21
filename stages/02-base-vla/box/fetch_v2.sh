#!/bin/bash
# The hook for the v2 data downloads. pipeline.sh starts this once, in the background, at the
# lowest CPU and disk priority (nice 19, ionice idle), and never waits for it; its output goes to
# ~/opi-job/fetch_v2.log. It does nothing yet: the v2 downloads go here later. Keep it safe to run
# again and to be killed at any point.
set -uo pipefail
echo "== $(date -u +%FT%TZ) fetch_v2: nothing to fetch yet"
