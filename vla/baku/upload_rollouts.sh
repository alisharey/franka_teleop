#!/usr/bin/env bash
# Converts the labelled policy rollouts (data/rollouts/<run>/) into the Failure_Detection
# format (failure_detection_export.py) in a temporary folder and uploads them to the HPC store. Runs
# relabelled since an earlier upload replace their old files there; nothing is kept locally.
#   vla/baku/upload_rollouts.sh
#   ROLLOUT_STORE=<cluster folder> vla/baku/upload_rollouts.sh    # another collection
#   POLICY=openvla_oft vla/baku/upload_rollouts.sh                 # the OpenVLA-OFT runs, into their own store
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$HERE/cluster.env"
POLICY="${POLICY:-baku}"
[[ $POLICY == openvla_oft ]] && DEFAULT_STORE=$CLUSTER_ROLLOUTS_OPENVLA_OFT || DEFAULT_STORE=$CLUSTER_ROLLOUTS
STORE="${ROLLOUT_STORE:-$DEFAULT_STORE}"
CALIBRATION="$(python3 -c "import json,os;print(os.path.basename(json.load(open('$ROOT/config/camera_calibration.json'))['session']))" 2> /dev/null || echo unversioned)"
TMP="$(mktemp -d -t franka_rollout_upload.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

if [[ $POLICY == openvla_oft ]]; then
  # OpenVLA-OFT: the hidden states are on the cluster (the server's <run>/openvla_oft.npz): the labelled runs' folders go next
  # to them (the full run, recording included) and the export runs there
  RUNS=$CLUSTER_OPENVLA/deploy/rollouts
  python3 - "$ROOT/data/rollouts" > "$TMP/runs.txt" <<'PY'
import json, sys
from pathlib import Path
for f in sorted(Path(sys.argv[1]).glob('*/rollout.json')):
    info = json.loads(f.read_text())
    if info.get('policy') == 'openvla_oft' and info.get('outcome') in ('success', 'failure', 'intervention'):
        print(f.parent.name)
PY
  [[ -s $TMP/runs.txt ]] || { echo "no labelled OpenVLA-OFT runs in data/rollouts"; exit 0; }
  rsync -a -r --files-from=<(sed 's#$#/#' "$TMP/runs.txt") "$ROOT/data/rollouts/" "$CLUSTER_HOST:$RUNS/"
  rsync -a "$HERE/failure_detection_export.py" "$CLUSTER_HOST:$CLUSTER_OPENVLA/deploy/"
  ssh "$CLUSTER_HOST" bash -s <<REMOTE
set -euo pipefail
source /apps/local/anaconda2023/etc/profile.d/conda.sh; conda activate /home/ali.abouzeid/.conda/envs/openvla-oft
OUT=\$(mktemp -d); trap 'rm -rf \$OUT' EXIT
mkdir -p "$STORE"; [[ -f "$STORE/tasks.json" ]] && cp "$STORE/tasks.json" \$OUT/tasks.json
python $CLUSTER_OPENVLA/deploy/failure_detection_export.py --out \$OUT/export --rollouts $RUNS --tasks \$OUT/tasks.json \
  --policy openvla_oft --suite "$(basename "$STORE")" --camera-calibration "$CALIBRATION"
cd \$OUT/export && for f in *.csv; do s=\${f%.csv}; o=\${s%--succ*}--succ\$((1 - \${s##*--succ})); rm -f "$STORE/\$o".{csv,pkl,meta.json,npz}; done
cp -r \$OUT/export/. "$STORE/"
echo "store: $CLUSTER_HOST:$STORE (\$(ls "$STORE" | grep -c '\.csv\$') rollouts)"
REMOTE
  echo "uploaded $(wc -l < "$TMP/runs.txt") labelled OpenVLA-OFT runs (full folders in $CLUSTER_HOST:$RUNS)"
  exit 0
fi

ssh "$CLUSTER_HOST" mkdir -p "$STORE"
# the store's task numbering; only a store without one starts a new one (a failed copy must not renumber)
if ssh "$CLUSTER_HOST" test -f "$STORE/tasks.json"; then
  scp -q "$CLUSTER_HOST:$STORE/tasks.json" "$TMP/tasks.json"
fi
"$HERE/.venv/bin/python" "$HERE/failure_detection_export.py" --out "$TMP/export" --tasks "$TMP/tasks.json" --policy "$POLICY" \
  --suite "$(basename "$STORE")" --camera-calibration "$CALIBRATION"

# a relabelled run has the other succ flag in its file names: remove that outdated copy
( cd "$TMP/export" && ls *.csv 2> /dev/null | sed -E 's/--succ([01])\.csv$/ \1/' |
    awk '{ print $1 "--succ" (1 - $2) }' ) > "$TMP/stale.txt"
if [[ -s "$TMP/stale.txt" ]]; then
  ssh "$CLUSTER_HOST" "cd '$STORE' && while read -r stem; do rm -f \"\$stem\".csv \"\$stem\".pkl \"\$stem\".meta.json \"\$stem\".npz; done" < "$TMP/stale.txt"
fi
rsync -a "$TMP/export/" "$CLUSTER_HOST:$STORE/"
echo "store: $CLUSTER_HOST:$STORE ($(ssh "$CLUSTER_HOST" "ls '$STORE' | grep -c '\.csv$'") rollouts)"
