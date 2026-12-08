#!/usr/bin/env bash
# Run every experiment and draw every figure, one figure after the other.
#   bash run_all.sh            full runs (about 17 minutes with 20 cores)
#   bash run_all.sh --smoke    a small subset of every experiment (a few minutes), output in results/smoke
# Finished jobs are kept: an interrupted run continues where it stopped.
# The log of each figure is written to results/logs/<figure>.log, a summary to results/logs/run_all.txt.
set -uo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
logs="${AE_RESULTS:-$root/results}/logs"
mkdir -p "$logs"
summary="$logs/run_all.txt"
[[ "${1:-}" == "--smoke" ]] && summary="$logs/run_all_smoke.txt"
: > "$summary"
status=0
for figure in fig01_motivation fig11_allgather_sizes fig12_allgather_faults fig13_allgather_shapes \
              fig14_alltoall_sizes fig15_alltoall_faults fig16_alltoall_shapes fig17_alltoallv_olmoe \
              fig18_alltoallv_faults fig19_scheduling_cost fig20_21_endtoend; do
    start=$(date +%s)
    if bash "$root/fig_experiments/$figure/run.sh" "$@" > "$logs/$figure.log" 2>&1; then result=ok; else result=FAILED; status=1; fi
    # the figure is still drawn when single jobs did not complete; they are listed at the end of its log
    if [[ $result == ok ]] && grep -Eq ' [1-9][0-9]* not completed' "$logs/$figure.log"; then result=partial; status=1; fi
    printf '%-26s %-7s %5d s\n' "$figure" "$result" $(( $(date +%s) - start )) | tee -a "$summary"
done
echo "figures: ${AE_RESULTS:-$root/results}/figures" | tee -a "$summary"
exit $status
