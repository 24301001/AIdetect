"""TinyJudge NPR line (PaddlePaddle 3.3.1).

Redirects Paddle weight/dataset caches to D-drive workspace cache before any
submodule imports `paddle`.
"""
from __future__ import annotations

import os
from pathlib import Path

_WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CACHE_ROOT = _WORKSPACE_ROOT / ".cache"
_PADDLE_HOME = Path(os.environ.get("TINYJUDGE_PADDLE_HOME", str(_DEFAULT_CACHE_ROOT / "paddle")))
_PADDLE_HOME.mkdir(parents=True, exist_ok=True)
os.environ["PADDLE_HOME"] = str(_PADDLE_HOME)
os.environ["USERPROFILE"] = str(_PADDLE_HOME)
os.environ["HOME"] = str(_PADDLE_HOME)
os.environ["XDG_CACHE_HOME"] = str(_DEFAULT_CACHE_ROOT)
