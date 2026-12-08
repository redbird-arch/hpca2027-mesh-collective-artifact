#!/bin/bash
# Fig. 23 session: run on every worker of the 4x4 slice at the same time, from the directory
# the upload archive was unpacked in:
#   bash tpu/session_fig23.sh
# Steps: device check, smoke test (one collective), the layer operators of the four workloads
# (compute, on the busiest card), every collective schedule of fig23/schedules/e2e_4x4
# through the ppermute executor.  Resumable.  Results: fig23/measured/; the worker that holds
# the results packs them into tpu_measured_fig23.tgz.
set -u -o pipefail
cd "$(dirname "$0")/.."
OUT=fig23/measured; mkdir -p $OUT
SPEC=fig23/layer_spec_4x4.json; MAN=fig23/schedules/e2e_4x4/manifest.json
LOCK=$OUT/.lock    # never start twice on one worker
if [ -e "$LOCK" ] && kill -0 "$(cat $LOCK)" 2>/dev/null; then echo "session already running (pid $(cat $LOCK))"; exit 0; fi
echo $$ > $LOCK; trap 'rm -f $LOCK' EXIT
LOG=$OUT/session.log
PYTHON=${PYTHON:-python3}
MESH_ARGS=${MESH_ARGS:-}    # empty on a TPU; "--rows 4 --cols 4" for a dry run on emulated CPU devices (see fig_experiments/common/tpu/README.md)
REPEAT=${REPEAT:-5}
echo "session start $(date)" | tee -a "$LOG"
# pause after every step: let the runtime tear down before the next program starts
run() { echo "== $* ($(date +%T))" | tee -a "$LOG"; "$@" 2>&1 | sed -u "/UserWarning\|warnings.warn/d" | tee -a "$LOG"; local rc=${PIPESTATUS[0]}; sleep 20; return $rc; }
run $PYTHON tpu/check_devices.py $MESH_ARGS --out $OUT/devices.json
run $PYTHON tpu/layer_bench.py $MESH_ARGS --spec $SPEC --schedules $MAN --skip-compute --models qwen3_32b --phases decode --batches 32 --methods wheel --repeat 2 --inner-repeat 2 --results $OUT/smoke \
  || { echo "SMOKE TEST FAILED" | tee -a "$LOG"; exit 1; }
run $PYTHON tpu/layer_bench.py $MESH_ARGS --spec $SPEC --schedules $MAN --skip-comm --repeat $REPEAT --results $OUT
run $PYTHON tpu/layer_bench.py $MESH_ARGS --spec $SPEC --schedules $MAN --skip-compute --repeat $REPEAT --inner-repeat 5 --results $OUT
echo "session end $(date)" | tee -a "$LOG"
if [ -f $OUT/4x4/layer_bench.json ]; then   # only the writer host has results
  tar czf tpu_measured_fig23.tgz --exclude .lock --exclude smoke $OUT && ls -la tpu_measured_fig23.tgz
fi
