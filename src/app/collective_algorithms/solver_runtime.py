"""Small runtime guards used by solver-backed collective wrappers."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Optional


@contextmanager
def solver_working_directory(path: Optional[str]):
    target = Path(path or ".").resolve()
    target.mkdir(parents=True, exist_ok=True)
    old_cwd = Path.cwd()
    old_lc_all = os.environ.get("LC_ALL")
    os.environ["LC_ALL"] = "C"
    os.chdir(target)
    try:
        yield target
    finally:
        os.chdir(old_cwd)
        if old_lc_all is None:
            os.environ.pop("LC_ALL", None)
        else:
            os.environ["LC_ALL"] = old_lc_all
