"""Configuration and paths; puts the Phase I-III packages (p1, p2, p3) on the import path."""
import sys
from functools import cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
for phase in ("phase1", "phase2", "phase3"):
    if str(ROOT.parent / phase) not in sys.path:
        sys.path.append(str(ROOT.parent / phase))


@cache
def cfg() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def path(key: str) -> Path:
    p = Path(cfg()["paths"][key])
    return p if p.is_absolute() else (ROOT / p).resolve()


def out(*parts: str) -> Path:
    p = path("out").joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
