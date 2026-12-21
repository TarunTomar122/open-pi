#!/bin/bash
# Drive the rented GPU machine from the laptop (works with the old bash macOS ships). The
# machine runs one milestone of run.sh at a time in tmux, so a dropped connection does not stop
# it. HOST is an SSH host name (an entry of ~/.ssh/config), or set OPI_BOX.
#
#   box.sh setup   HOST [--ref REF]       packages, uv, the repo at REF, the Hugging Face token and
#                                         the private leak patterns
#   box.sh start   HOST [--ref REF] [settings] -- MILESTONE [ARGS]
#                                         check out REF and start run.sh MILESTONE in tmux, e.g.
#                                         -- 2a  |  -- 2b --to 5000  |  -- eval 2b:5000 --full
#                                         |  -- video --to 5000  |  -- bench  |  -- rollouts
#   box.sh wait    HOST [KEY]             wait until the milestone ends (wait.sh; run it in the background)
#   box.sh status  HOST                   milestone, phase, last step, GPU, disk, markers
#   box.sh logs    HOST [-n LINES]        the end of the log
#   box.sh summary HOST                   every milestone's summary and every eval
#   box.sh stop    HOST                   save a checkpoint, upload it and end; start the same again to resume
#   box.sh attach  HOST                   open the tmux session (detach with Ctrl-b d)
#
# Settings for start go into ~/opi-job/job.env on the machine and stay there for later starts
# (run.sh lists every key): --set KEY=VALUE, --micro-batch N, --compile, --data DIR,
# --smoke (laptop-sized models on the CPU, test run ids), --reset-settings (forget the earlier ones).
# --dry-run with any command prints the commands instead of running them.
#
# The ref must be a commit that is on GitHub: the machine clones the public repository. The token
# goes over SSH on standard input into a file of mode 600; it is never printed or put on a
# command line. The same goes for the private leak patterns (~/.config/open-pi/private-patterns.txt),
# which clean everything the machine uploads to the public run repository.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCAL_REPO="$(cd "$HERE/../../.." && pwd)"
GH_URL="https://github.com/TarunTomar122/open-pi.git"
TOKEN_FILE="${OPI_HF_TOKEN_FILE:-$HOME/.config/open-pi/hf_token}"
PATTERNS_FILE="${OPI_PRIVATE_PATTERNS:-$HOME/.config/open-pi/private-patterns.txt}"
# shellcheck disable=SC2088  # the tilde is for the remote shell
JOB_DIR='~/opi-job'
SESSION=opi

die() { echo "box.sh: $*" >&2; exit 1; }
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit "${1:-0}"; }

CMD="${1:-}"; [ -n "$CMD" ] || usage 1; shift
case "$CMD" in -h|--help|help) usage 0 ;; esac
HOST="${OPI_BOX:-}"
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then HOST="$1"; shift; fi
[ -n "$HOST" ] || die "no host: give one after the command or set OPI_BOX"

REF=main DRY=0 RESET=0 ENV_LINES=() MILESTONE=() WAIT_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --) shift; MILESTONE=("$@"); break ;;
        --ref) REF="$2"; shift ;;
        --dry-run) DRY=1 ;;
        --micro-batch) [[ "$2" =~ ^(4|8|16|32|64|128|256)$ ]] || die "--micro-batch must divide 256"; ENV_LINES+=("MICRO_BATCH=$2"); shift ;;
        --compile) ENV_LINES+=("COMPILE=1") ;;
        --smoke) ENV_LINES+=("MODE=smoke" "RUN_2A=test-smoke-2a" "RUN_2B=test-smoke-2b" "RUN_3=test-smoke-video") ;;
        --reset-settings) RESET=1 ;;
        --set) [[ "$2" =~ ^[A-Z][A-Z0-9_]*=[A-Za-z0-9_.,:/~+-]*$ ]] || die "--set KEY=VALUE: a capital key, a plain value"
            ENV_LINES+=("$2"); shift ;;
        --data) [[ "$2" =~ ^[A-Za-z0-9_./~-]+$ ]] || die "--data: a plain path"; ENV_LINES+=("OPI_DATA=$2"); shift ;;
        -n) LINES_N="$2"; shift ;;
        *) if [ "$CMD" = wait ]; then WAIT_ARGS+=("$1"); else die "unknown option $1 (box.sh --help)"; fi ;;
    esac
    shift
done

# Run a command on the machine: one shell line, standard input from the caller.
remote() {
    if [ "$DRY" = 1 ]; then echo "+ ssh $HOST $(printf '%q ' "$1")"; return 0; fi
    ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 "$HOST" "$1"
}

resolve_ref() {
    # The machine clones GitHub, so the commit must be there: a branch or tag name is resolved on
    # GitHub itself; a commit id must be contained in a branch fetched from GitHub.
    git -C "$LOCAL_REPO" fetch -q origin || die "git fetch origin failed"
    local sha
    sha=$(git -C "$LOCAL_REPO" ls-remote origin "refs/heads/$REF" "refs/tags/$REF" | awk 'NR==1{print $1}')
    if [ -z "$sha" ]; then
        sha=$(git -C "$LOCAL_REPO" rev-parse --verify -q "$REF^{commit}") || die "unknown ref $REF"
        [ -n "$(git -C "$LOCAL_REPO" branch -r --contains "$sha" 2>/dev/null)" ] || die "$REF ($sha) is on no branch on GitHub; push it first"
    fi
    git -C "$LOCAL_REPO" cat-file -e "$sha:stages/02-base-vla/box/run.sh" 2>/dev/null \
        || die "commit $sha has no stages/02-base-vla/box/run.sh; push the box scripts first"
    echo "$sha"
}

# Copy a secret file ($1, local) to ~/.config/open-pi/$2 on the machine, over SSH on standard input:
# never on a command line, never printed.
send_secret() {
    local src="$1" name="$2"
    if [ "$DRY" = 1 ]; then echo "+ ssh $HOST 'umask 077; mkdir -p ~/.config/open-pi && cat > ~/.config/open-pi/$name' < $src"; return; fi
    remote "umask 077; mkdir -p ~/.config/open-pi && cat > ~/.config/open-pi/$name.new && chmod 600 ~/.config/open-pi/$name.new && mv ~/.config/open-pi/$name.new ~/.config/open-pi/$name" < "$src" \
        || die "could not copy $name"
    remote "test -s ~/.config/open-pi/$name && stat -c '$name on the machine: mode %a, %s bytes' ~/.config/open-pi/$name"
}

send_secrets() {
    [ -r "$TOKEN_FILE" ] && [ -s "$TOKEN_FILE" ] || die "no Hugging Face token at $TOKEN_FILE"
    send_secret "$TOKEN_FILE" hf_token
    # The run repository is public: the uploads are cleaned with these patterns. Without them the
    # machine uploads no text files (logs, metrics), only checkpoints.
    if [ -r "$PATTERNS_FILE" ] && [ -s "$PATTERNS_FILE" ]; then
        send_secret "$PATTERNS_FILE" private-patterns.txt
    else
        echo "box.sh: WARNING no private pattern file at $PATTERNS_FILE; the machine will upload no logs or metrics" >&2
    fi
}

checkout_line() {   # a shell line that clones the repo if needed and checks out $1
    echo "set -e; [ -d ~/open-pi/.git ] || git clone -q $GH_URL ~/open-pi; cd ~/open-pi; git fetch -q origin; git checkout -q --detach $1; echo \"repo at \$(git log --oneline -1)\""
}

cmd_setup() {
    local sha; sha=$(resolve_ref) || exit 1
    echo "== setting up $HOST at $sha"
    if [ "$DRY" = 1 ]; then echo "+ ssh $HOST bash -s < $HERE/setup.sh"; else
        remote 'bash -s' < "$HERE/setup.sh" || die "setup failed"
    fi
    remote "$(checkout_line "$sha")" || die "clone or checkout failed"
    send_secrets
    echo "== setup done; next: box.sh start $HOST --ref $sha -- 2a"
}

cmd_start() {
    [ "${#MILESTONE[@]}" -gt 0 ] || die "start needs a milestone after --, e.g. box.sh start $HOST -- 2a"
    [[ "${MILESTONE[0]}" =~ ^(2a|2b|video|eval|bench|rollouts)$ ]] || die "unknown milestone ${MILESTONE[0]}"
    local a; for a in "${MILESTONE[@]}"; do [[ "$a" =~ ^[A-Za-z0-9_.:/~=+-]+$ ]] || die "milestone argument '$a': plain words only"; done
    local sha; sha=$(resolve_ref) || exit 1
    remote "[ -f $JOB_DIR/pid ] && kill -0 \$(cat $JOB_DIR/pid) 2>/dev/null && { echo \"a milestone is running: \$(cat $JOB_DIR/current 2>/dev/null) (box.sh stop first)\"; exit 1; }; exit 0" \
        || die "not starting a second milestone"
    remote 'test -s ~/.config/open-pi/hf_token' || [ "$DRY" = 1 ] || die "no token on the machine; run box.sh setup"
    remote "$(checkout_line "$sha")" || die "checkout failed"
    # Merge the settings into job.env: a key given now replaces its earlier line.
    local lines=("SESSION_TAG=$(date -u +%Y%m%dT%H%M)" ${ENV_LINES[@]+"${ENV_LINES[@]}"}) merge="mkdir -p $JOB_DIR; touch $JOB_DIR/job.env"
    [ "$RESET" = 1 ] && merge+="; : > $JOB_DIR/job.env"
    local l; for l in "${lines[@]}"; do
        merge+="; { grep -v '^${l%%=*}=' $JOB_DIR/job.env; echo '$l'; } > $JOB_DIR/job.env.new; mv $JOB_DIR/job.env.new $JOB_DIR/job.env"
    done
    remote "$merge; echo '== job.env:'; sed 's/^/   /' $JOB_DIR/job.env" || die "could not write job.env"
    # tmux keeps the milestone alive when SSH drops; the log also goes to a file for status and backups.
    remote "cd ~/open-pi && tmux kill-session -t $SESSION 2>/dev/null; tmux new-session -d -s $SESSION \
'bash stages/02-base-vla/box/run.sh ${MILESTONE[*]} >> $JOB_DIR/job.log 2>&1; echo milestone ended; sleep 86400' && echo started run.sh ${MILESTONE[*]} in tmux session $SESSION" \
        || die "could not start the milestone"
    echo "== wait for it with: $HERE/wait.sh $HOST > wait.log 2>&1 &   (or box.sh status $HOST)"
}

case "$CMD" in
    setup) cmd_setup ;;
    start) cmd_start ;;
    wait) if [ "$DRY" = 1 ]; then echo "+ $HERE/wait.sh $HOST ${WAIT_ARGS[*]-}"; else exec "$HERE/wait.sh" "$HOST" ${WAIT_ARGS[@]+"${WAIT_ARGS[@]}"}; fi ;;
    status) remote "cd ~/open-pi 2>/dev/null && bash stages/02-base-vla/box/run.sh status; echo \"tmux=\$(tmux has-session -t $SESSION 2>/dev/null && echo 1 || echo 0)\"; echo \"repo=\$(git -C ~/open-pi log --oneline -1 2>/dev/null)\"; echo \"uptime=\$(uptime | sed 's/.*up/up/')\"" ;;
    logs) remote "tail -n ${LINES_N:-60} $JOB_DIR/job.log" ;;
    summary) remote "cd ~/open-pi && bash stages/02-base-vla/box/run.sh summary" ;;
    stop) remote "cd ~/open-pi && bash stages/02-base-vla/box/run.sh stop" ;;
    attach) if [ "$DRY" = 1 ]; then echo "+ ssh -t $HOST tmux attach -t $SESSION"; else exec ssh -t "$HOST" tmux attach -t "$SESSION"; fi ;;
    *) die "unknown command $CMD (box.sh --help)" ;;
esac
