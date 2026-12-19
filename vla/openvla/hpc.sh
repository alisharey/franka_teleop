#!/usr/bin/env bash
# OpenVLA-OFT on a GPU node of the cluster for the deploy page (vla/baku/deploy.py), run from this PC, as
# vla/baku/live/hpc.sh does for live imitation:
#   STEP=50000 vla/openvla/hpc.sh start   # copies server.py + wire.py into openvla-franka/deploy (next to oft_model.py),
#                                # takes a GPU node (job $ALLOC, $HOURS h) unless it is held, starts the server on it with
#                                # the merged checkpoint of step $STEP and forwards its port to 127.0.0.1:47950 (a server
#                                # already running is left as it is: the tunnel only)
#   STEP=... vla/openvla/hpc.sh restart   # as start, ending a running server first (another STEP, new code)
#   vla/openvla/hpc.sh log       # the server's output
#   vla/openvla/hpc.sh stop      # the server, the tunnel and the node are given up
# STEP=<n>: <run>/merged/step_<n> of the OFT run $RUN (default oft-discrete-2cam-chunk8); merge one first on the
# cluster: python train/merge_lora_oft.py --run runs/$RUN --step <n>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../baku/cluster.env"
PORT=47950
ALLOC=${ALLOC:-openvla-server}
RUN=$CLUSTER_OPENVLA/runs/${RUN:-oft-discrete-2cam-chunk8}
DEPLOY=$CLUSTER_OPENVLA/deploy
TOKEN=$HERE/../baku/runs/live_token     # the live-imitation secret, shared
TUNNEL=/tmp/openvla_tunnel_$USER        # ssh control socket

case "${1:-}" in
  start|restart)
    MODEL=$RUN/merged/step_$(printf %06d "${STEP:?STEP=<checkpoint step> (merged under $RUN/merged)}")
    echo "OpenVLA-OFT on the cluster (job $ALLOC, $MODEL): a few minutes to load, longer while it waits for a GPU node ..."
    [[ -f $TOKEN ]] || (umask 077; python3 -c "import secrets; print(secrets.token_hex(16))" > "$TOKEN")
    ssh "$CLUSTER_HOST" "mkdir -p $DEPLOY; test -f $MODEL/config.json" || { echo "no merged model $MODEL (train/merge_lora_oft.py --run runs/$(basename $RUN) --step $STEP)"; exit 1; }
    rsync -a "$HERE/server.py" "$HERE/../baku/live/wire.py" "$CLUSTER_HOST:$DEPLOY/"
    rsync -a --chmod=600 "$TOKEN" "$CLUSTER_HOST:$DEPLOY/.token"
    NODE=$(ssh "$CLUSTER_HOST" bash -s <<REMOTE
set -euo pipefail
job() { squeue -u \$USER -h -n $ALLOC -t RUNNING -o "%i %N" | head -1; }
if [[ -z "\$(job)" ]]; then
  tmux new -d -s $ALLOC "salloc --partition=ws-ia --nodes=1 --ntasks=12 --mem=50G --gres=gpu:1 --time=${HOURS:-8}:00:00 --job-name=$ALLOC bash -c 'sleep infinity'"
  for _ in \$(seq 1 120); do [[ -n "\$(job)" ]] && break; sleep 5; done
fi
[[ -n "\$(job)" ]] || { echo "no GPU node after 10 min (squeue -n $ALLOC)" >&2; exit 1; }
read -r JOB NODE <<< "\$(job)"
if [[ $1 == start ]] && tmux has-session -t =openvla 2> /dev/null; then echo "\$NODE running"; exit 0; fi
if tmux has-session -t =openvla 2> /dev/null; then
  srun --overlap --jobid=\$JOB -n1 pkill -TERM -f "[s]erver.py --ckpt" < /dev/null || true
  for _ in \$(seq 1 30); do tmux has-session -t =openvla 2> /dev/null || break; sleep 1; done
fi
tmux kill-session -t =openvla 2> /dev/null || true
tmux new -d -s openvla "srun --overlap --jobid=\$JOB -n1 bash -c 'source /apps/local/anaconda2023/etc/profile.d/conda.sh; conda activate /home/ali.abouzeid/.conda/envs/openvla-oft; cd $DEPLOY; OPENVLA_TOKEN=\\\$(cat $DEPLOY/.token) exec python -u server.py --ckpt $MODEL --port $PORT' > $DEPLOY/server.log 2>&1"
for _ in \$(seq 1 300); do grep -q "openvla-oft on port" $DEPLOY/server.log 2> /dev/null && break; sleep 1; done
grep -q "openvla-oft on port" $DEPLOY/server.log || { echo "the server did not start:" >&2; tail -20 $DEPLOY/server.log >&2; exit 1; }
echo \$NODE
REMOTE
    )
    [[ -n $NODE ]] || { echo "the server's node is not known: nothing was started" >&2; exit 1; }
    if [[ $NODE == *" running" ]]; then
      echo "a server is already running: left as it is (hpc.sh restart replaces it)"
      NODE=${NODE%% *}
    else
      ssh -S "$TUNNEL" -O exit "$CLUSTER_HOST" 2> /dev/null || true
    fi
    ssh -S "$TUNNEL" -O check "$CLUSTER_HOST" 2> /dev/null \
      || ssh -f -N -M -S "$TUNNEL" -o ExitOnForwardFailure=yes -L "$PORT:$NODE:$PORT" "$CLUSTER_HOST"
    echo "OpenVLA-OFT on $NODE, here at 127.0.0.1:$PORT: load 'OpenVLA-OFT on the cluster' on the deploy page (./record.sh --deploy)" ;;
  log) ssh "$CLUSTER_HOST" tail -n "${2:-30}" "$DEPLOY/server.log" ;;
  stop)
    ssh "$CLUSTER_HOST" "tmux kill-session -t =openvla 2> /dev/null; scancel -u \$USER -n $ALLOC; tmux kill-session -t $ALLOC 2> /dev/null; true"
    ssh -S "$TUNNEL" -O exit "$CLUSTER_HOST" 2> /dev/null || true ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
