# Sourced by every run.sh: activates the conda environment and applies the resource limits.
AE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export AE_ROOT
if [[ "${CONDA_DEFAULT_ENV:-}" != "mesh_collectives" ]]; then
    conda_base="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
    # shellcheck disable=SC1091
    source "$conda_base/etc/profile.d/conda.sh"
    conda activate mesh_collectives
fi
set -a
# shellcheck disable=SC1091
source "$AE_ROOT/setup/limits.env"
set +a
# --smoke runs keep their output apart from the full runs
if [[ " $* " == *" --smoke "* ]]; then
    export AE_RESULTS="${AE_RESULTS:-$AE_ROOT/results}/smoke"
fi
export PYTHONPATH="$AE_ROOT/src/app" PYTHONHASHSEED=0 LC_ALL=C MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ! -x "$AE_ROOT/src/build/trace_demo" ]]; then
    echo "The simulator is not built. Run: bash setup/install.sh" >&2
    exit 1
fi
