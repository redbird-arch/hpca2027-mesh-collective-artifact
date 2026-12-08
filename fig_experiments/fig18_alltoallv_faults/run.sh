#!/usr/bin/env bash
# fig18_alltoallv_faults: run the experiment (a small subset with --smoke) and draw the figure.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../common/env.sh"
python "$here/run.py" "$@"
python "$here/plot.py"
