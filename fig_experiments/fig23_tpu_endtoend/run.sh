#!/usr/bin/env bash
# fig23_tpu_endtoend: turn the operator bench of the TPU session into the end-to-end table
# and draw Fig. 23.  The schedules and the measurements come from the steps in
# fig_experiments/common/tpu/README.md; nothing is measured here.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../common/env.sh"
python "$here/merge.py"
python "$here/plot.py"
