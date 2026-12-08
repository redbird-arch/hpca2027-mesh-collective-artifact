"""Run one tiny AllGather and one tiny AllToAll through the full pipeline (seconds)."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fig_experiments/common"))
os.environ["AE_RESULTS"] = tempfile.mkdtemp(prefix="ae_selfcheck_")
import ae  # noqa: E402

jobs = [ae.Job("allgather", m, 3, 3, "selfcheck", "healthy", data="1mb") for m in ("wheel", "wave", "tacos", "bald_bt")]
jobs += [ae.Job("alltoall", m, 3, 3, "selfcheck", "healthy", data="1mb") for m in ("twodline", "water", "bald", "bald_bt")]
results = ae.run("selfcheck", jobs)
sys.exit(0 if all(r["status"] == "completed" for r in results.values()) else 1)
