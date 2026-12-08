#!/usr/bin/env bash
# Self-check: tools, built binaries, Gurobi licence, and one tiny simulation per collective.
set -uo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/fig_experiments/common/env.sh"
fail=0
say() { printf '%-34s %s\n' "$1" "$2"; }
for tool in python make "${CXX:-g++}" flex bison; do
    if command -v "$tool" >/dev/null; then say "$tool" ok; else say "$tool" MISSING; fail=1; fi
done
for file in trace_demo tacos_cli libbald_backtrack.so libwater.so; do
    if [[ -e "$root/src/build/$file" ]]; then say "src/build/$file" ok; else say "src/build/$file" MISSING; fail=1; fi
done
if python - >/dev/null 2>&1 <<'PY'
import gurobipy as gp
m = gp.Model(); x = m.addVars(2100); m.setObjective(x.sum()); m.optimize()
PY
then say "Gurobi licence" "ok (full size models)"
else say "Gurobi licence" "NOT AVAILABLE: Fig. 19 will be drawn without its TE-CCL points"
fi
if python "$root/setup/selfcheck.py"; then say "simulation self-check" ok; else say "simulation self-check" FAILED; fail=1; fi
exit $fail
