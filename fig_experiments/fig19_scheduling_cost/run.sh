#!/usr/bin/env bash
# fig19_scheduling_cost: run the experiment (one repetition with --smoke) and draw the figure.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../common/env.sh"
python "$here/run.py" "$@"
python "$here/plot.py"
