#!/bin/bash
# Fig. 22 session: run on every worker of the 4x4 slice at the same time, from the directory
# the upload archive was unpacked in:
#   bash tpu/session_fig22.sh
# Steps: device check, smoke test (one schedule), every schedule of fig22/schedules/4x4
# through the ppermute executor (5 timed runs of 5 back-to-back executions each).
# Resumable (finished cases are skipped).  Results: fig22/measured/; the worker that holds
# the results packs them into tpu_measured_fig22.tgz.
set -u -o pipefail
cd "$(dirname "$0")/.."
OUT=fig22/measured; mkdir -p $OUT
MAN=fig22/schedules/4x4/manifest.json
LOCK=$OUT/.lock    # never start twice on one worker
if [ -e "$LOCK" ] && kill -0 "$(cat $LOCK)" 2>/dev/null; then echo "session already running (pid $(cat $LOCK))"; exit 0; fi
echo $$ > $LOCK; trap 'rm -f $LOCK' EXIT
LOG=$OUT/session.log
PYTHON=${PYTHON:-python3}
MESH_ARGS=${MESH_ARGS:-}    # empty on a TPU; "--rows 4 --cols 4" for a dry run on emulated CPU devices (see fig_experiments/common/tpu/README.md)
echo "session start $(date)" | tee -a "$LOG"
# pause after every step: let the runtime tear down before the next program starts
run() { echo "== $* ($(date +%T))" | tee -a "$LOG"; "$@" 2>&1 | sed -u "/UserWarning\|warnings.warn/d" | tee -a "$LOG"; local rc=${PIPESTATUS[0]}; sleep 20; return $rc; }
run $PYTHON tpu/check_devices.py $MESH_ARGS --out $OUT/devices.json
run $PYTHON tpu/run_schedule.py $MESH_ARGS --manifest $MAN --filter alltoall_links2_water_131072kb --repeat 2 --inner-repeat 2 --results $OUT/smoke \
  || { echo "SMOKE TEST FAILED" | tee -a "$LOG"; exit 1; }
run $PYTHON tpu/run_schedule.py $MESH_ARGS --manifest $MAN --repeat ${REPEAT:-5} --inner-repeat 5 --max-card-gb 4 --results $OUT/ppermute
echo "session end $(date)" | tee -a "$LOG"
if [ -f $OUT/ppermute/4x4/summary.json ]; then   # only the writer host has results
  tar czf tpu_measured_fig22.tgz --exclude .lock $OUT && ls -la tpu_measured_fig22.tgz
fi
