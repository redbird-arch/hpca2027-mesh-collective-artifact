#!/usr/bin/env bash
# fig11_allgather_sizes: run the experiment (a small subset with --smoke) and draw the figure.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../common/env.sh"
python "$here/run.py" "$@"
python "$here/plot.py"
