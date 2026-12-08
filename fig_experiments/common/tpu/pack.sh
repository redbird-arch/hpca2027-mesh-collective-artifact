#!/bin/bash
# Pack what the TPU workers need (executor scripts, session scripts, generated schedules)
# into results/tpu/tpu_upload.tgz.  Run after the two generators:
#   bash fig_experiments/common/tpu/pack.sh            # both figures
#   bash fig_experiments/common/tpu/pack.sh fig22      # one figure
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
figures="$here/../.."
results="${AE_RESULTS:-$here/../../../results}/tpu"
figs="${*:-fig22 fig23}"
stage="$(mktemp -d)"; trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/tpu"
cp "$here"/check_devices.py "$here"/mesh.py "$here"/run_schedule.py "$here"/layer_bench.py "$stage/tpu/"
# on the workers the two session scripts sit next to the executor
cp "$figures/fig22_tpu_validation/session.sh" "$stage/tpu/session_fig22.sh"
cp "$figures/fig23_tpu_endtoend/session.sh" "$stage/tpu/session_fig23.sh"
for fig in $figs; do
  case "$fig" in
    fig22) [ -f "$results/fig22/schedules/4x4/manifest.json" ] || { echo "no schedules for Fig. 22: run fig_experiments/fig22_tpu_validation/make_schedules.py"; exit 1; }
           mkdir -p "$stage/fig22/schedules/4x4"
           cp "$results"/fig22/schedules/4x4/*.json "$stage/fig22/schedules/4x4/"; rm -f "$stage/fig22/schedules/4x4/adaptive_manifest.json" ;;
    fig23) [ -f "$results/fig23/schedules/e2e_4x4/manifest.json" ] || { echo "no schedules for Fig. 23: run fig_experiments/fig23_tpu_endtoend/make_schedules.py"; exit 1; }
           mkdir -p "$stage/fig23/schedules"
           cp "$results/fig23/layer_spec_4x4.json" "$stage/fig23/"; cp -r "$results/fig23/schedules/e2e_4x4" "$stage/fig23/schedules/" ;;
    *) echo "unknown figure $fig (fig22 or fig23)"; exit 1 ;;
  esac
done
tar czf "$results/tpu_upload.tgz" -C "$stage" .
ls -la "$results/tpu_upload.tgz"
