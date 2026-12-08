#!/usr/bin/env bash
# fig20_21_endtoend: run the end-to-end experiment and draw Figs. 20 and 21.
# With --smoke only the first 60 communication cases are run and nothing is drawn.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../common/env.sh"
out="${AE_RESULTS:-$AE_ROOT/results}/fig20_21_endtoend"
driver="$AE_ROOT/src/app/endtoend/run_endtoend.py"
if [[ "${1:-}" == "--smoke" ]]; then
    python "$driver" --output "$out" --stage prepare
    python "$driver" --output "$out" --stage run --max-cases 60
    exit 0
fi
python "$driver" --output "$out" --stage all
python "$here/plot.py"
