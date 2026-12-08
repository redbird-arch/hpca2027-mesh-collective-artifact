#!/usr/bin/env bash
# fig01_motivation: draw the four link-workload panels of Fig. 1 (no simulation).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../common/env.sh"
python "$here/plot.py"
