#!/usr/bin/env bash
# Create the conda environment, build the simulator and native libraries, run a self-check.
#   bash setup/install.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
conda_base="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
# shellcheck disable=SC1091
source "$conda_base/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -qx mesh_collectives; then
    conda env create -f "$root/setup/environment.yml"
fi
conda activate mesh_collectives
make -C "$root/src" ae -j4
make -C "$root/src" booksim -j4
bash "$root/setup/check.sh"
