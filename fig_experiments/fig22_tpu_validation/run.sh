#!/usr/bin/env bash
# fig22_tpu_validation: join the predictions with the TPU measurements and draw Fig. 22.
# The schedules and the measurements come from the steps in fig_experiments/common/tpu/README.md; nothing is
# measured here.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../common/env.sh"
python "$here/merge.py"
python "$here/plot.py"
