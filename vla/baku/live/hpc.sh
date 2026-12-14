#!/usr/bin/env bash
# The learner on a GPU node of the cluster (vla/baku/cluster.env), run from this PC:
#   vla/baku/live/hpc.sh start   # copies live/*.py there, takes a GPU node (job $ALLOC, $HOURS h) unless it is held,
#                                # starts the learner on it and forwards its port to 127.0.0.1:47940
#                                # (a learner already running there is left as it is: the tunnel only)
#   vla/baku/live/hpc.sh restart # as start, ending a running learner first (it saves its weights): for new code
#   vla/baku/live/hpc.sh log     # the learner's output
#   vla/baku/live/hpc.sh stop    # the learner saves its newest weights and ends; the tunnel and the node are given up
# INIT=<snapshot on the cluster>: what a new task starts from (default: the 6-task BAKU with 16-step chunks).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../cluster.env"
PORT=47940
ALLOC=${ALLOC:-live-learner}
INIT=${INIT:-$CLUSTER_BAKU/baku/exp_local/franka_teleop_resnet_train/1209_130553_vqbet_seed_2/snapshot/100000.pt}
RUNS=$CLUSTER_BAKU/live_runs
TOKEN=$HERE/../runs/live_token          # shared by the learner and the actor; made once
TUNNEL=/tmp/live_learner_tunnel_$USER   # ssh control socket
PY=$HERE/../.venv/bin/python

case "${1:-}" in
  start|restart)
    echo "the learner on the cluster (job $ALLOC): about a minute when it has to start, longer while it waits for a GPU node ..."
    [[ -f $TOKEN ]] || (umask 077; python3 -c "import secrets; print(secrets.token_hex(16))" > "$TOKEN")
    ssh "$CLUSTER_HOST" "mkdir -p $CLUSTER_BAKU/live $RUNS"
    rsync -a "$HERE"/*.py "$CLUSTER_HOST:$CLUSTER_BAKU/live/"
    rsync -a --chmod=600 "$TOKEN" "$CLUSTER_HOST:$RUNS/.token"
    NODE=$(ssh "$CLUSTER_HOST" bash -s <<REMOTE
set -euo pipefail
job() { squeue -u \$USER -h -n $ALLOC -t RUNNING -o "%i %N" | head -1; }
if [[ -z "\$(job)" ]]; then
  tmux new -d -s $ALLOC "salloc --partition=ws-ia --nodes=1 --ntasks=12 --mem=50G --gres=gpu:1 --time=${HOURS:-8}:00:00 --job-name=$ALLOC bash -c 'sleep infinity'"
  for _ in \$(seq 1 120); do [[ -n "\$(job)" ]] && break; sleep 5; done
fi
[[ -n "\$(job)" ]] || { echo "no GPU node after 10 min (squeue -n $ALLOC)" >&2; exit 1; }
read -r JOB NODE <<< "\$(job)"
if [[ $1 == start ]] && tmux has-session -t learner 2> /dev/null; then echo "\$NODE running"; exit 0; fi
if tmux has-session -t learner 2> /dev/null; then   # a running learner: asked to end (it saves its newest weights)
  srun --overlap --jobid=\$JOB -n1 pkill -TERM -f "[l]earner.py --init" < /dev/null || true   # (not this script's input)
  for _ in \$(seq 1 30); do tmux has-session -t learner 2> /dev/null || break; sleep 1; done
fi
tmux kill-session -t learner 2> /dev/null || true
tmux new -d -s learner "srun --overlap --jobid=\$JOB -n1 bash -c 'source /apps/local/anaconda2023/etc/profile.d/conda.sh; conda activate baku; cd $CLUSTER_BAKU/live; LIVE_TOKEN=\\\$(cat $RUNS/.token) exec python -u learner.py --init $INIT --runs $RUNS --baku $CLUSTER_BAKU/baku --port $PORT' > $RUNS/learner.log 2>&1"
for _ in \$(seq 1 60); do grep -q "learner on port" $RUNS/learner.log 2> /dev/null && break; sleep 1; done
grep -q "learner on port" $RUNS/learner.log || { echo "the learner did not start:" >&2; tail -20 $RUNS/learner.log >&2; exit 1; }
echo \$NODE
REMOTE
    )
    [[ -n $NODE ]] || { echo "the learner's node is not known: nothing was started" >&2; exit 1; }
    if [[ $NODE == *" running" ]]; then
      echo "a learner is already running: left as it is (hpc.sh restart replaces it)"
      NODE=${NODE%% *}
    else
      ssh -S "$TUNNEL" -O exit "$CLUSTER_HOST" 2> /dev/null || true
    fi
    ssh -S "$TUNNEL" -O check "$CLUSTER_HOST" 2> /dev/null \
      || ssh -f -N -M -S "$TUNNEL" -o ExitOnForwardFailure=yes -L "$PORT:$NODE:$PORT" "$CLUSTER_HOST"
    echo "learner on $NODE, here at 127.0.0.1:$PORT (runs: $CLUSTER_HOST:$RUNS)" ;;
  log) ssh "$CLUSTER_HOST" tail -n "${2:-30}" "$RUNS/learner.log" ;;
  stop)
    (cd "$HERE" && LIVE_TOKEN=$(cat "$TOKEN") "$PY" -c "import os, wire; wire.Client('127.0.0.1', $PORT, os.environ['LIVE_TOKEN']).call('quit')") \
      || echo "the learner did not answer (already ended?)"
    sleep 5
    ssh "$CLUSTER_HOST" "tail -n 2 $RUNS/learner.log; scancel -u \$USER -n $ALLOC; tmux kill-session -t learner 2> /dev/null; tmux kill-session -t $ALLOC 2> /dev/null; true"
    ssh -S "$TUNNEL" -O exit "$CLUSTER_HOST" 2> /dev/null || true ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
